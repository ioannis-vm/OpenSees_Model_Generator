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
  const temp = await fs.mkdtemp(path.join(os.tmpdir(), "osmg-batch-"));
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1000 },
    acceptDownloads: true,
  });
  const errors = [];
  let batches = 0,
    singles = 0;
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("request", (r) => {
    if (r.url().endsWith("/api/analyze-batch")) batches++;
    if (r.url().endsWith("/api/analyze")) singles++;
  });
  async function openBatch() {
    await page.getByRole("menuitem", { name: "Analysis", exact: true }).click();
    await page
      .getByRole("menuitem", { name: "Set Load Cases to Run…" })
      .click();
    await page.getByRole("dialog", { name: "Set Load Cases to Run" }).waitFor();
  }
  async function resultText(pattern) {
    await page.waitForFunction(
      (p) => new RegExp(p).test(document.querySelector(".editor").innerText),
      pattern,
    );
  }
  const saveState = page.getByLabel("Project save state");
  try {
    await page.goto(process.env.OSMG_STUDIO_URL || "http://127.0.0.1:8765/");
    await openBatch();
    assert.equal(await page.getByLabel("Run case WIND").isChecked(), true);
    assert.equal(await page.getByLabel("Run case GRAVITY").isChecked(), false);
    await page.getByRole("button", { name: "Cancel", exact: true }).click();
    assert.equal(batches, 0);
    assert.equal(await saveState.innerText(), "No unsaved changes");
    await openBatch();
    await page.getByLabel("Run case GRAVITY").check();
    await page.getByLabel("Batch load steps").fill("2");
    await page.getByLabel("Batch parallel workers").selectOption("2");
    await page.screenshot({ path: path.join(temp, "set-cases.png") });
    await page.getByRole("button", { name: "Run selected cases" }).click();
    await page
      .getByText(/Batch completed · 2 succeeded · 0 failed/)
      .waitFor({ timeout: 90000 });
    await resultText("0\\.0225");
    await page.screenshot({ path: path.join(temp, "batch-success.png") });
    await page
      .getByRole("button", { name: "Batch case GRAVITY succeeded" })
      .click();
    await page.waitForFunction(
      () =>
        document.querySelector('[aria-label="Analysis case"]').value ===
        "GRAVITY",
    );
    await resultText("-0\\.00000375");
    await page.getByLabel("Analysis case").selectOption("WIND");
    await resultText("0\\.0225");
    assert.equal(batches, 1);
    assert.equal(singles, 0);
    assert.equal(await saveState.innerText(), "No unsaved changes");
    assert.equal(
      await page.getByRole("button", { name: "Undo model edit" }).isDisabled(),
      true,
    );
    const download = page.waitForEvent("download");
    await page.getByRole("button", { name: "Save JSON" }).click();
    const filename = path.join(temp, "project.osmg.json");
    await (await download).saveAs(filename);
    const project = JSON.parse(await fs.readFile(filename, "utf8"));
    assert.equal("results" in project, false);
    assert.equal("batch" in project, false);
    await page.getByRole("button", { name: /Load cases/ }).click();
    await page.getByLabel("N2 FX").fill("10000");
    await page.getByLabel("N2 FX").press("Tab");
    await page.getByRole("button", { name: /Results 0/ }).click();
    assert.equal(await page.getByLabel("Case batch results").count(), 0);
    await resultText("No analysis results");
    // A finite extreme load overflows the actual native solver and produces
    // a genuine failed case; the independent valid WIND case must survive.
    project.project.cases.push({
      name: "Extreme",
      loads: [{ node: "N2", values: [1e308, 0, 0] }],
    });
    project.analysis.caseName = "Extreme";
    const partial = path.join(temp, "partial.osmg.json");
    await fs.writeFile(partial, JSON.stringify(project));
    page.once("dialog", (d) => void d.accept());
    await page.locator("input[type=file]").setInputFiles(partial);
    await page.waitForFunction(
      () =>
        document.querySelector('[aria-label="Analysis case"]').value ===
        "Extreme",
    );
    await openBatch();
    await page.getByLabel("Run case WIND").check();
    await page.getByLabel("Batch load steps").fill("1");
    await page.getByLabel("Batch parallel workers").selectOption("2");
    await page.getByRole("button", { name: "Run selected cases" }).click();
    await page
      .getByText(/Batch completed · 1 succeeded · 1 failed/)
      .waitFor({ timeout: 90000 });
    await resultText("0\\.0225");
    await page
      .getByRole("button", { name: "Batch case Extreme failed" })
      .click();
    await resultText("Selected case failed · no results available");
    assert.match(
      await page.getByLabel("Case batch results").innerText(),
      /solve_failed/,
    );
    await page.screenshot({ path: path.join(temp, "batch-partial.png") });
    await page
      .getByRole("button", { name: "Batch case WIND succeeded" })
      .click();
    await resultText("0\\.0225");
    assert.equal(batches, 2);
    assert.equal(singles, 0);
    assert.equal(await saveState.innerText(), "No unsaved changes");
    assert.deepEqual(errors, []);
    console.log(
      "Native batch workflow, partial failure, cached selection, invalidation and clean save state verified:",
      temp,
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
