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
  assert.equal(model.cases[0].loads[0].values[0], 10000);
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
  // Desktop menu dialogs are transactional. Cancel changes neither case
  // nor step settings; OK commits an explicitly chosen value.
  await page.getByRole("button", { name: "Example", exact: true }).click();
  await page.getByRole("menuitem", { name: "Analysis", exact: true }).click();
  await page.getByRole("menuitem", { name: "Analysis options…" }).click();
  await page.getByLabel("Number of steps").fill("8");
  await page.screenshot({ path: path.join(temp, "analysis-dialog.png") });
  await page.getByRole("button", { name: "Cancel", exact: true }).click();
  assert.equal(await page.getByLabel("Static load steps").inputValue(), "4");
  await page.getByRole("menuitem", { name: "Analysis", exact: true }).click();
  await page.getByRole("menuitem", { name: "Analysis options…" }).click();
  await page.getByLabel("Number of steps").fill("3");
  await page.getByRole("button", { name: "OK", exact: true }).click();
  assert.equal(await page.getByLabel("Static load steps").inputValue(), "3");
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
  const drawn = JSON.parse(await fs.readFile(drawnPath, "utf8"));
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
  console.log(
    "Browser smoke test: real API solve 2D cantilever 0.0225 m; quarter-step 0.005625 m; reaction -20000 N; edit load and re-solve 0.01125 m; JSON save/load; dependent deletion blocked; 3D solve; menu dialogs; typed-length midpoint drawing; connected-model solve; page errors",
    errors,
  );
  await browser.close();
  assert.deepEqual(errors, []);
  console.log("Smoke-test artifacts:", temp);
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
