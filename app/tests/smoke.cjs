const { chromium } = require("playwright");
const fs = require("node:fs/promises");
const os = require("node:os");
const path = require("node:path");
const assert = require("node:assert/strict");
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || undefined,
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
  console.log(
    "Browser smoke test: real API solve 2D cantilever 0.0225 m; quarter-step 0.005625 m; reaction -20000 N; edit load and re-solve 0.01125 m; JSON save/load; dependent deletion blocked; 3D solve; page errors",
    errors,
  );
  await browser.close();
  assert.deepEqual(errors, []);
  console.log("Smoke-test artifacts:", temp);
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
