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
  await page
    .getByRole("button", { name: "Member diagram", exact: true })
    .click();
  const diagram = page.getByRole("dialog", { name: "Member demand diagram" });
  await diagram
    .getByLabel("Selected member demand diagram")
    .waitFor({ timeout: 30000 });
  const extreme = async () =>
    Math.max(
      Math.abs(
        Number(await diagram.getByTestId("demand-min").getAttribute("title")),
      ),
      Math.abs(
        Number(await diagram.getByTestId("demand-max").getAttribute("title")),
      ),
    );
  assert.ok(Math.abs((await extreme()) - 69000) < 1e-3);
  await page.screenshot({ path: path.join(temp, "member-moment-diagram.png") });
  await diagram.getByLabel("Force or moment component").selectOption("Fy");
  assert.ok(Math.abs((await extreme()) - 26000) < 1e-3);
  await diagram
    .getByRole("button", { name: "Station 0–1", exact: true })
    .click();
  await page.screenshot({ path: path.join(temp, "member-shear-diagram.png") });
  const demandDownload = page.waitForEvent("download");
  await diagram
    .getByRole("button", { name: "Export demand JSON", exact: true })
    .click();
  const demandPath = path.join(temp, "member-demand.osmg-demand.json");
  await (await demandDownload).saveAs(demandPath);
  const nativeDemand = JSON.parse(await fs.readFile(demandPath, "utf8"));
  assert.equal(
    nativeDemand.response.input_sha256,
    record.response.provenance.input_sha256,
  );
  assert.equal(nativeDemand.response.member, "B1");
  assert.equal(nativeDemand.response.step_number, 4);
  await diagram.getByRole("button", { name: "Close member diagram" }).click();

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

  // SAP-style explicit pattern definitions, then independent named static
  // case factors. No automatic weights or default code factors.
  await page.getByRole("button", { name: "Example", exact: true }).click();
  await page.getByRole("menuitem", { name: "Define", exact: true }).click();
  await page.getByRole("menuitem", { name: "Load patterns…" }).click();
  await page.getByLabel("Load pattern name").fill("WIND-P");
  await page.getByRole("button", { name: "OK", exact: true }).click();
  await page.getByRole("button", { name: /Nodes 2/ }).click();
  await page.getByLabel("Node N2 name").click({ button: "right" });
  await page
    .getByRole("menuitem", { name: /Assign load to pattern WIND-P/ })
    .click();
  await page.getByLabel("N2 FX").fill("10000");
  await page.getByLabel("N2 FX").press("Tab");
  await page.screenshot({ path: path.join(temp, "pattern-assignments.png") });
  await page.getByRole("menuitem", { name: "Define", exact: true }).click();
  await page.getByRole("menuitem", { name: "Load cases…" }).click();
  await page.getByLabel("Load case", { exact: true }).selectOption("");
  await page.getByLabel("Case name", { exact: true }).fill("PATTERN-WIND");
  await page.getByLabel("Pattern factor WIND-P").fill("2");
  await page.screenshot({ path: path.join(temp, "pattern-case-dialog.png") });
  await page.getByRole("button", { name: "OK", exact: true }).click();
  assert.equal(
    await page.getByLabel("Analysis case").inputValue(),
    "PATTERN-WIND",
  );
  assert.match(
    await page.locator(".editor").innerText(),
    /Reusable pattern factors/,
  );
  await page.getByRole("button", { name: "Run analysis" }).click();
  await page.getByText(/Analysis completed/).waitFor({ timeout: 90000 });
  assert.match(await page.locator(".editor").innerText(), /0.0225/);
  await page.getByRole("button", { name: /Load patterns 1/ }).click();
  await page.getByRole("button", { name: "Edit pattern", exact: true }).click();
  await page.getByLabel("Load pattern name").fill("WIND-EDIT");
  await page.getByRole("button", { name: "OK", exact: true }).click();
  await page
    .getByRole("button", { name: "Delete pattern", exact: true })
    .click();
  assert.match(await page.getByRole("alert").innerText(), /load cases first/);
  await page.getByRole("button", { name: "Dismiss warning" }).click();
  await page.getByRole("button", { name: /Load cases/ }).click();
  assert.match(await page.locator(".editor").innerText(), /WIND-EDIT/);

  // Member properties are native per-element OpenSees transformations,
  // not a global nonlinear-case checkbox. Cancel does not mutate the model.
  await page.getByRole("button", { name: /Members 1/ }).click();
  await page.getByLabel("Member B1 name").click({ button: "right" });
  await page.getByRole("menuitem", { name: /Edit properties/ }).click();
  assert.equal(
    await page.getByLabel("Frame local angle radians").isDisabled(),
    true,
  );
  await page.getByLabel("Frame transformation").selectOption("PDelta");
  await page.getByRole("button", { name: "Cancel", exact: true }).click();
  assert.equal(
    await page.getByLabel("B1 transformation").inputValue(),
    "Linear",
  );
  await page.getByLabel("Member B1 name").click({ button: "right" });
  await page.getByRole("menuitem", { name: /Edit properties/ }).click();
  await page.getByLabel("Frame transformation").selectOption("PDelta");
  await page.screenshot({ path: path.join(temp, "frame-properties.png") });
  await page.getByRole("button", { name: "OK", exact: true }).click();
  assert.equal(
    await page.getByLabel("B1 transformation").inputValue(),
    "PDelta",
  );
  await page.getByLabel("Member B1 name").click({ button: "right" });
  await page
    .getByRole("menuitem", { name: /Assign load to pattern WIND-EDIT/ })
    .click();
  assert.match(
    await page.getByRole("alert").innerText(),
    /Linear member transformation/,
  );
  await page.getByRole("button", { name: "Dismiss warning" }).click();
  await page.getByRole("button", { name: "Run analysis" }).click();
  await page.getByText(/Analysis completed/).waitFor({ timeout: 90000 });
  await page.getByRole("button", { name: "Member end actions" }).click();
  assert.match(
    await page.locator(".editor").innerText(),
    /Native local nodal-end resisting actions/,
  );
  await page
    .getByRole("button", { name: "Member diagram", exact: true })
    .click();
  const nonlinearDialog = page.getByRole("dialog", {
    name: "Member demand diagram",
  });
  assert.match(
    await nonlinearDialog.innerText(),
    /unavailable for non-Linear member transformations/,
  );
  assert.equal(
    await nonlinearDialog.getByLabel("Selected member demand diagram").count(),
    0,
  );
  await nonlinearDialog
    .getByRole("button", { name: "Close member diagram" })
    .click();
  await page.getByLabel("Dimensionality").selectOption("3D Frame");
  await page.getByRole("button", { name: /Members 1/ }).click();
  await page.getByLabel("Member B1 name").click({ button: "right" });
  await page.getByRole("menuitem", { name: /Edit properties/ }).click();
  await page.getByLabel("Frame transformation").selectOption("Linear");
  await page.getByLabel("Frame local angle radians").fill(String(Math.PI / 2));
  await page.getByRole("button", { name: "OK", exact: true }).click();
  await page.getByRole("button", { name: "Run analysis" }).click();
  await page.getByText(/Analysis completed/).waitFor({ timeout: 90000 });
  assert.match(await page.locator(".editor").innerText(), /0.0225/);
  const patternedDownload = page.waitForEvent("download");
  await page.getByRole("button", { name: "Save JSON" }).click();
  const patternedPath = path.join(temp, "patterned-frame.osmg.json");
  await (await patternedDownload).saveAs(patternedPath);
  const patterned = JSON.parse(await fs.readFile(patternedPath, "utf8"));
  assert.equal(patterned.project.beams[0].transf_type, "Linear");
  assert.equal(patterned.project.beams[0].angle, Math.PI / 2);
  assert.equal(patterned.project.load_patterns[0].name, "WIND-EDIT");
  assert.deepEqual(
    patterned.project.cases.find((c) => c.name === "PATTERN-WIND")
      .pattern_factors,
    { "WIND-EDIT": 2 },
  );
  await page.screenshot({ path: path.join(temp, "patterned-3d-results.png") });
  await page.getByRole("button", { name: "Member end actions" }).click();
  await page.locator(".editor tbody tr").first().click();
  await page
    .getByRole("button", { name: "Member diagram", exact: true })
    .click();
  const spatialDiagram = page.getByRole("dialog", {
    name: "Member demand diagram",
  });
  await spatialDiagram.getByLabel("Selected member demand diagram").waitFor();
  const spatialExtreme = async () =>
    Math.max(
      Math.abs(
        Number(
          await spatialDiagram.getByTestId("demand-min").getAttribute("title"),
        ),
      ),
      Math.abs(
        Number(
          await spatialDiagram.getByTestId("demand-max").getAttribute("title"),
        ),
      ),
    );
  const bendZ = await spatialExtreme();
  await spatialDiagram
    .getByLabel("Force or moment component")
    .selectOption("My");
  const bendY = await spatialExtreme();
  assert.ok(Math.abs(Math.max(bendY, bendZ) - 60000) < 1e-3);
  await page.screenshot({
    path: path.join(temp, "patterned-member-diagram.png"),
  });
  await spatialDiagram
    .getByRole("button", { name: "Close member diagram" })
    .click();
  // Model-only modal/RSA definitions use project-supplied data; they are not
  // fake modal runs and do not invent automatic weight/spectrum values.
  await page.getByRole("menuitem", { name: "Define", exact: true }).click();
  await page
    .getByRole("menuitem", { name: "Mass sources", exact: true })
    .click();
  await page
    .getByRole("button", { name: "+ Mass source", exact: true })
    .click();
  await page.getByLabel("Dynamic definition name").fill("MASS-A");
  await page.getByRole("button", { name: "OK", exact: true }).click();
  await page.getByRole("button", { name: "+ Node mass", exact: true }).click();
  await page.getByLabel("Mass assignment 1 node").selectOption("N2");
  await page.getByLabel("N2 mX").fill("1000");
  await page.getByLabel("N2 mX").press("Tab");
  await page.getByLabel("N2 mY").fill("1000");
  await page.getByLabel("N2 mY").press("Tab");
  await page.getByLabel("N2 mZ").fill("1000");
  await page.getByLabel("N2 mZ").press("Tab");
  await page.screenshot({ path: path.join(temp, "mass-source.png") });
  await page.getByRole("menuitem", { name: "Define", exact: true }).click();
  await page
    .getByRole("menuitem", { name: "Modal cases", exact: true })
    .click();
  await page.getByRole("button", { name: "+ Modal case", exact: true }).click();
  await page.getByLabel("Dynamic definition name").fill("MODE-A");
  await page.getByLabel("Modal mass source").selectOption("MASS-A");
  await page.getByLabel("Number of modes").fill("3");
  await page.getByRole("button", { name: "OK", exact: true }).click();
  await page.getByRole("menuitem", { name: "Define", exact: true }).click();
  await page
    .getByRole("menuitem", { name: "Response spectra", exact: true })
    .click();
  await page
    .getByRole("button", { name: "+ Spectrum case", exact: true })
    .click();
  await page.getByLabel("Dynamic definition name").fill("SPEC-A");
  await page.getByLabel("Spectrum modal case").selectOption("MODE-A");
  await page.getByLabel("Spectrum excitation direction").selectOption("1");
  await page
    .getByLabel("Spectrum period and acceleration pairs")
    .fill("1,2\n0,3");
  await page.getByRole("button", { name: "OK", exact: true }).click();
  assert.match(
    await page.getByRole("alert").innerText(),
    /strictly increasing/,
  );
  await page
    .getByLabel("Spectrum period and acceleration pairs")
    .fill("0,2\n0.5,3\n1,1");
  await page.screenshot({ path: path.join(temp, "spectrum-definition.png") });
  await page.getByRole("button", { name: "OK", exact: true }).click();
  await page.getByRole("button", { name: "Mass sources", exact: true }).click();
  await page.getByRole("button", { name: "Rename source" }).click();
  await page.getByLabel("Dynamic definition name").fill("MASS-NEW");
  await page.getByRole("button", { name: "OK", exact: true }).click();
  await page
    .getByRole("button", { name: "Delete source", exact: true })
    .click();
  assert.match(
    await page.getByRole("alert").innerText(),
    /references from modal cases/,
  );
  await page.getByRole("button", { name: "Dismiss warning" }).click();
  await page.getByRole("button", { name: "Modal cases", exact: true }).click();
  assert.match(await page.locator(".editor").innerText(), /MASS-NEW/);
  await page.getByRole("button", { name: "Edit modal case MODE-A" }).click();
  await page.getByLabel("Dynamic definition name").fill("MODE-NEW");
  await page.getByRole("button", { name: "OK", exact: true }).click();
  await page
    .getByRole("button", { name: "Delete modal case MODE-NEW" })
    .click();
  assert.match(await page.getByRole("alert").innerText(), /spectrum cases/);
  await page.getByRole("button", { name: "Dismiss warning" }).click();
  await page
    .getByRole("button", { name: "Response spectra", exact: true })
    .click();
  assert.match(await page.locator(".editor").innerText(), /MODE-NEW/);
  await page.getByLabel("Dimensionality").selectOption("2D Frame");
  assert.match(
    await page.getByRole("alert").innerText(),
    /Dimension conversion is unavailable/,
  );
  assert.equal(
    await page.getByLabel("Dimensionality").inputValue(),
    "3D Frame",
  );
  await page.getByRole("button", { name: "Dismiss warning" }).click();
  const dynamicDownload = page.waitForEvent("download");
  await page.getByRole("button", { name: "Save JSON" }).click();
  const dynamicPath = path.join(temp, "modal-spectrum.osmg.json");
  await (await dynamicDownload).saveAs(dynamicPath);
  const dynamicModel = JSON.parse(
    await fs.readFile(dynamicPath, "utf8"),
  ).project;
  assert.deepEqual(dynamicModel.mass_sources, [
    {
      name: "MASS-NEW",
      masses: [{ node: "N2", values: [1000, 1000, 1000, 0, 0, 0] }],
    },
  ]);
  assert.deepEqual(dynamicModel.modal_cases, [
    { name: "MODE-NEW", mass_source: "MASS-NEW", num_modes: 3 },
  ]);
  assert.deepEqual(dynamicModel.response_spectrum_cases, [
    {
      name: "SPEC-A",
      modal_case: "MODE-NEW",
      excitation_dof: 1,
      periods: [0, 0.5, 1],
      accelerations: [2, 3, 1],
    },
  ]);
  await page.screenshot({ path: path.join(temp, "dynamic-definitions.png") });
  // Rename a real node with mass/load/member references, then independently
  // verify a mass-only node cannot be deleted until its assignment is removed.
  await page.getByRole("button", { name: /Nodes 2/ }).click();
  await page.getByLabel("Node N2 name").fill("TIP");
  await page.getByLabel("Node N2 name").press("Tab");
  await page.getByRole("menuitem", { name: "Define", exact: true }).click();
  await page
    .getByRole("menuitem", { name: "Mass sources", exact: true })
    .click();
  assert.equal(
    await page.getByLabel("Mass assignment 1 node").inputValue(),
    "TIP",
  );
  await page.getByRole("button", { name: /Nodes 2/ }).click();
  await page.getByRole("button", { name: "+ Node", exact: true }).click();
  await page.getByRole("menuitem", { name: "Define", exact: true }).click();
  await page
    .getByRole("menuitem", { name: "Mass sources", exact: true })
    .click();
  await page.getByRole("button", { name: "+ Node mass", exact: true }).click();
  await page.getByLabel("Mass assignment 2 node").selectOption("N2");
  await page.getByRole("button", { name: /Nodes 3/ }).click();
  await page.getByLabel("Node N2 name").click({ button: "right" });
  await page.getByRole("menuitem", { name: "Delete object" }).click();
  assert.match(await page.getByRole("alert").innerText(), /mass assignments/);
  await page.getByRole("button", { name: "Dismiss warning" }).click();
  await page.getByRole("menuitem", { name: "Define", exact: true }).click();
  await page
    .getByRole("menuitem", { name: "Mass sources", exact: true })
    .click();
  await page.getByRole("button", { name: "Delete mass N2" }).click();
  await page.getByRole("button", { name: /Nodes 3/ }).click();
  await page.getByLabel("Node N2 name").click({ button: "right" });
  await page.getByRole("menuitem", { name: "Delete object" }).click();
  assert.equal(await page.getByLabel("Node N2 name").count(), 0);

  console.log(
    "Browser smoke test: real API solve 2D cantilever 0.0225 m; quarter-step 0.005625 m; reaction -20000 N; edit load and re-solve 0.01125 m; JSON save/load; dependent deletion blocked; 3D solve; menu dialogs; typed-length midpoint drawing; connected-model solve; native member demands and provenance exports; model-only combination definitions, rename/delete safety, reusable load patterns and native frame transformation edits; actual linear member demand diagrams and explicit nonlinear unavailability; model-only mass/modal/spectrum definitions with reference safety; page errors",
    errors,
  );
  await browser.close();
  assert.deepEqual(errors, []);
  console.log("Smoke-test artifacts:", temp);
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
