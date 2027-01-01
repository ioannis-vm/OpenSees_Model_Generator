/** Offline shell/brick model-diff reports render genuine before/after topology. */
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const os = require("node:os");
const { pathToFileURL } = require("node:url");
const { execFileSync } = require("node:child_process");

const root = path.resolve(__dirname, "../..");
(async () => {
  const tmp = await fs.mkdtemp(path.join(os.tmpdir(), "osmg-native-diff-"));
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || undefined,
    args: process.env.OSMG_CHROMIUM_ARGS ? JSON.parse(process.env.OSMG_CHROMIUM_ARGS) : undefined,
  });
  try {
    for (const fixture of [
      {file:"studio_shell.osmg.json", properties:"shell_sections", members:"shells", type:"ShellMITC4", edges:4, changed:"Shell sections", property:"section"},
      {file:"studio_solid.osmg.json", properties:"solid_materials", members:"bricks", type:"stdBrick", edges:12, changed:"Solid materials", property:"material"},
    ]) {
      const input = path.join(root, "examples", fixture.file);
      const model = JSON.parse(await fs.readFile(input, "utf8"));
      assert.equal(model[fixture.members].length, 1);
      model[fixture.properties][0].e_mod *= 2;
      const edited = path.join(tmp, fixture.file);
      const output = path.join(tmp, fixture.type + ".html");
      await fs.writeFile(edited, JSON.stringify(model));
      execFileSync(process.env.PYTHON || "python", [
        "-m", "osmg.workbench.model_diff", input, edited, output,
      ], {cwd:root, stdio:"pipe"});
      const page = await browser.newPage({viewport:{width:1280,height:900}});
      const errors = [];
      page.on("pageerror", error => errors.push(error.message));
      const external = [];
      page.on("request", req => {
        if (!req.url().startsWith("file:")) external.push(req.url());
      });
      await page.goto(pathToFileURL(output).href);
      const edges = page.locator("#geometry line").filter({
        has: page.locator("title").filter({hasText: fixture.type})
      });
      const prior = edges.filter({hasText:"before"});
      const current = edges.filter({hasText:"after"});
      await current.first().waitFor();
      assert.equal(await prior.count(), fixture.edges);
      assert.equal(await current.count(), fixture.edges);
      assert.equal(await page.locator("#derived").innerText(), "1");
      await page.locator("#affected summary").click();
      assert.match(await page.locator("#affectedNames").innerText(),
        new RegExp(fixture.type + ".*references changed " + fixture.property));
      assert.match(await page.locator("#tableBody").innerText(), new RegExp(fixture.changed));
      // The current-layer switch leaves only the old edge topology in the SVG.
      await page.locator('[data-layer="after"]').uncheck();
      assert.equal(await current.count(), 0);
      assert.equal(await prior.count(), fixture.edges);
      // Native element titles and their actual click handlers expose type,
      // property reference, and original ordered edge endpoints.
      await prior.first().dispatchEvent("click");
      assert.match(await page.locator("#inspector").innerText(),
        new RegExp(fixture.type + ".*before.*" + fixture.property + ".*→"));
      await page.locator('[data-layer="after"]').check();
      assert.equal(await current.count(), fixture.edges);
      assert.equal(await prior.count(), fixture.edges);
      await page.locator("#labels").uncheck();
      await page.locator("#labels").check();
      assert.deepEqual(errors, []);
      assert.deepEqual(external, []);
      await page.close();
      console.log(fixture.type + ": portable native model diff rendered " + fixture.edges + " edges per version");
    }
  } finally {
    await browser.close();
    await fs.rm(tmp, {recursive:true, force:true});
  }
})().catch(error => {console.error(error);process.exitCode=1;});
