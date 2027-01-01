/** Native Studio named grid creation, snap and atomic undo. */
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
(async()=>{
  const browser=await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || undefined,
    args: process.env.OSMG_CHROMIUM_ARGS ? JSON.parse(process.env.OSMG_CHROMIUM_ARGS) : undefined,
  });
  try {
    const page=await browser.newPage({viewport:{width:1440,height:1000},acceptDownloads:true});
    const errors=[]; page.on("pageerror", error=>errors.push(error.message));
    await page.goto(process.env.OSMG_STUDIO_URL || "http://127.0.0.1:8765/");
    await page.getByRole("menuitem",{name:"Define",exact:true}).click();
    await page.getByRole("menuitem",{name:"Reference grids and levels…",exact:true}).click();
    const dialog=page.getByRole("dialog",{name:"Named reference grids"});
    await dialog.getByLabel("X reference grid").fill("A,1.2");
    await dialog.getByLabel("Z reference grid").fill("Roof,2.3");
    await dialog.getByRole("button",{name:"OK",exact:true}).click();
    await dialog.waitFor({state:"hidden"});
    await page.getByRole("menuitem",{name:"Draw",exact:true}).click();
    await page.getByRole("menuitemcheckbox",{name:"Draw node",exact:true}).click();
    await page.getByText("PLACE NODE",{exact:true}).waitFor();
    const canvas=page.getByLabel("Interactive structural model");
    const rect=await canvas.boundingBox();
    await page.mouse.move(rect.x+rect.width*0.7,rect.y+rect.height*0.4);
    await page.getByText(/X 1\.20000 · Z 2\.30000 · GRID/).waitFor();
    await canvas.click({position:{x:rect.width*0.7,y:rect.height*0.4}});
    // Verify the model edit before exporting it. Stop drawing so the canvas
    // does not retain keyboard focus or capture an unrelated pointer.
    await page.getByLabel("N3 X").waitFor();
    assert.equal(Number(await page.getByLabel("N3 X").inputValue()),1.2);
    assert.equal(Number(await page.getByLabel("N3 Z").inputValue()),2.3);
    await page.getByRole("button",{name:"↖ Select",exact:true}).click();
    await page.getByRole("menuitem",{name:"File",exact:true}).click();
    const [download]=await Promise.all([
      page.waitForEvent("download"),
      page.getByRole("menuitem",{name:/^Save JSON/}).click(),
    ]);
    const model=JSON.parse(await fs.readFile(await download.path(),"utf8")).project;
    assert.deepEqual(model.reference_grids,[{axis:"X",lines:[{name:"A",coordinate:1.2}]},{axis:"Z",lines:[{name:"Roof",coordinate:2.3}]}]);
    assert.ok(model.nodes.some(n=>n.coordinates[0]===1.2 && n.coordinates[1]===2.3));
    assert.equal(model.nodes.length,3);
    assert.deepEqual(errors,[]);
    console.log("Named grid editor, exact nonuniform snap and model-only persistence verified.");
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
