/** Real backend/GUI template preview, replacement and native equilibrium. */
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || undefined,
    args: process.env.OSMG_CHROMIUM_ARGS ? JSON.parse(process.env.OSMG_CHROMIUM_ARGS) : undefined,
  });
  const page = await browser.newPage({ baseURL: process.env.OSMG_STUDIO_URL || "http://127.0.0.1:8765/", viewport: { width: 1440, height: 1000 } });
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  try {
    await page.goto(process.env.OSMG_STUDIO_URL || "http://127.0.0.1:8765/");
    await page.getByRole("menuitem", { name: "File", exact: true }).click();
    await page.getByText("New building template…", { exact: true }).click();
    const dialog = page.getByRole("dialog", { name: "New building template" });
    await dialog.getByRole("button", { name: "Preview", exact: true }).click();
    await dialog.getByText("Declare the consistent force-length unit system.").waitFor();
    await dialog.getByLabel("Model units").fill("N-m");
    await dialog.getByLabel("X grid (name,coordinate)").fill("A,0\nB,4\nC,11");
    await dialog.getByLabel("Y grid (name,coordinate)").fill("1,0\n2,5");
    await dialog.getByLabel("Levels (name,elevation)").fill("Base,0\nL1,3\nRoof,7");
    for (const [label, value] of [["E",200e9],["G",77e9],["A",0.025],["Iy",0.0004],["Iz",0.0006],["J",0.00012]]) {
      await dialog.getByLabel("Section 1 "+label, {exact:true}).fill(String(value));
    }
    await dialog.getByRole("button", { name: "Fix all", exact:true }).click();
    await dialog.getByLabel("Optional floor forces (level,basis,Fx,Fy,Fz)").fill("L1,total_equal,0,0,-6000\nRoof,total_tributary_area,0,0,-12000");
    const responsePromise = page.waitForResponse(r => r.url().endsWith("/api/building-template") && r.request().method() === "POST");
    await dialog.getByRole("button", { name: "Preview", exact: true }).click();
    const response = await responsePromise;
    assert.equal(response.status(), 200);
    const model = await response.json();
    await dialog.getByText(/18 nodes, 26 members, 6 base supports, 12 nodal loads/).waitFor();
    assert.deepEqual(model.reference_grids, [
      {axis:"X",lines:[{name:"A",coordinate:0},{name:"B",coordinate:4},{name:"C",coordinate:11}]},
      {axis:"Y",lines:[{name:"1",coordinate:0},{name:"2",coordinate:5}]},
      {axis:"Z",lines:[{name:"Base",coordinate:0},{name:"L1",coordinate:3},{name:"Roof",coordinate:7}]}
    ]);
    assert.equal(model.nodes.length, 18);
    assert.equal(model.beams.length, 26);
    assert.equal(model.nodes.find(n=>n.name==="N.Roof.C.2").coordinates[0],11);
    assert.ok(!Object.hasOwn(model,"case_name") && !Object.hasOwn(model,"steps"));
    const downloadPromise = page.waitForEvent("download");
    await dialog.getByRole("button", {name:"Download model recipe JSON"}).click();
    const download = await downloadPromise;
    const recipe = JSON.parse(await fs.readFile(await download.path(), "utf8"));
    assert.deepEqual(recipe, response.request().postDataJSON());
    assert.ok(!Object.hasOwn(recipe,"case_name") && !Object.hasOwn(recipe,"steps"));
    const replay = await page.request.post("/api/building-template", {data:recipe});
    assert.equal(replay.status(),200);
    assert.deepEqual(await replay.json(),model);
    // The model from the actual UI must be solvable by the same API.
    const analysis = await page.request.post("/api/analyze", { data: {...model,case_name:"STATIC",steps:1} });
    assert.equal(analysis.status(),200,await analysis.text());
    const result = await analysis.json();
    const sum = Object.values(result.steps[0].reactions).reduce((a,r)=>a+r[2],0);
    assert.ok(Math.abs(sum-18000)<1e-5, String(sum));
    page.on("dialog", d => d.accept());
    await dialog.getByRole("button", { name: "Create building", exact: true }).click();
    await dialog.waitFor({state:"hidden"});
    assert.equal(await page.getByLabel("Model name").inputValue(), "Building frame");
    await page.getByLabel("Drawing work plane").selectOption("XY");
    await page.getByLabel("Named work plane datum").selectOption("Roof");
    assert.equal(Number(await page.getByLabel("Work plane offset").inputValue()), 7);
    await page.getByRole("button", {name:"Undo model edit"}).click();
    assert.match(await page.getByLabel("Model name").inputValue(),/Cantilever/);
    assert.deepEqual(errors,[]);
    console.log("Native building template UI, model-only expansion and 18000 N vertical equilibrium verified.");
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
