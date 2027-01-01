const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || undefined,
    args: process.env.OSMG_CHROMIUM_ARGS ? JSON.parse(process.env.OSMG_CHROMIUM_ARGS) : undefined,
  });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, acceptDownloads: true });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  async function savedModel() {
    const download = page.waitForEvent("download");
    await page.getByRole("button", {name: "Save JSON"}).click();
    return JSON.parse(await fs.readFile(await (await download).path(), "utf8")).project;
  }
  try {
    await page.goto(process.env.OSMG_STUDIO_URL || "http://127.0.0.1:8765/");
    await page.getByRole("menuitem", {name: "Edit", exact: true}).click();
    await page.getByRole("menuitem", {name: "Batch assign / replicate…", exact: true}).click();
    await page.getByRole("button", {name: "Clear selection"}).click();
    await page.getByRole("button", {name: "Add members by section"}).click();
    await page.getByLabel("Operation", {exact: true}).selectOption("replicate");
    await page.getByLabel("Offset Z", {exact: true}).fill("3");
    await page.getByRole("button", {name: "Preview model edit"}).click();
    await page.getByText(/Translated node coincides exactly/).waitFor();
    await page.getByLabel("Offset Z", {exact: true}).fill("0");
    await page.getByLabel("Offset X", {exact: true}).fill("5");
    await page.getByLabel("Copy explicit supports").check();
    await page.getByLabel("Copy existing pattern and inline case loads").check();
    await page.getByRole("button", {name: "Preview model edit"}).click();
    await page.getByText(/Validated candidate: 4 nodes, 2 members/).waitFor();
    await page.getByRole("button", {name: "Apply model edit"}).click();
    const model = await savedModel();
    assert.deepEqual(model.nodes.find(n => n.name === "N2.R1").coordinates, [5, 3]);
    assert.deepEqual(model.beams.find(b => b.name === "B1.R1").start, "N1.R1");
    assert.equal(model.supports.length, 2);
    assert.equal(model.cases.find(c => c.name === "WIND").loads.length, 2);
    await page.getByRole("button",{name:"Run analysis"}).click();
    await page.getByText(/Analysis completed/).waitFor({timeout:90000});
    await page.getByRole("button", {name: "Undo model edit"}).click();
    assert.equal((await savedModel()).nodes.length, 2);
    await page.getByRole("menuitem", {name: "Define", exact: true}).click();
    await page.getByRole("menuitem", {name: "Load patterns…", exact: true}).click();
    await page.getByLabel("Load pattern name").fill("P");
    await page.getByRole("button", {name:"OK", exact:true}).click();
    async function assignLoad(mode, value) {
      await page.getByRole("menuitem", {name: "Edit", exact: true}).click();
      await page.getByRole("menuitem", {name: "Batch assign / replicate…", exact: true}).click();
      await page.getByRole("button", {name: "Clear selection"}).click();
      await page.getByRole("group", {name: "Select nodes"}).getByLabel("N2", {exact:true}).check();
      await page.getByLabel("Nodal load pattern", {exact:true}).selectOption("P");
      await page.getByLabel("Load assignment mode", {exact:true}).selectOption(mode);
      await page.getByLabel("Nodal FX", {exact:true}).fill(String(value));
      await page.getByRole("button", {name: "Preview model edit"}).click();
      await page.getByText(/Validated candidate: 2 nodes, 1 members/).waitFor();
      await page.getByRole("button", {name: "Apply model edit"}).click();
    }
    await assignLoad("add", 125);
    await assignLoad("add", -25);
    assert.equal((await savedModel()).load_patterns[0].loads.length,2);
    await assignLoad("replace", -75);
    assert.deepEqual((await savedModel()).load_patterns[0].loads,[{node:"N2",values:[-75,0,0]}]);
    assert.deepEqual(errors, []);
    console.log("Bulk selection, collision rejection, native copy solve and single undo verified.");
  } finally { await browser.close(); }
})().catch(e => { console.error(e); process.exitCode = 1; });
