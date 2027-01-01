/** Browser operation-count regression on an explicit 256-brick model. */
const { chromium } = require("playwright");
const assert = require("node:assert/strict");

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || undefined,
    args: process.env.OSMG_CHROMIUM_ARGS ? JSON.parse(process.env.OSMG_CHROMIUM_ARGS) : undefined,
  });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
    await page.addInitScript(() => {
      window.meshFills = 0;
      const fill = CanvasRenderingContext2D.prototype.fill;
      CanvasRenderingContext2D.prototype.fill = function (...args) {
        if (this.fillStyle === "rgba(89, 145, 184, 0.15)") window.meshFills += 1;
        return fill.apply(this, args);
      };
    });
    await page.goto(process.env.OSMG_STUDIO_URL || "http://127.0.0.1:8765/");
    const nodes = [];
    const bricks = [];
    const name = (i,j,k) => `N.${i}.${j}.${k}`;
    for (let i=0; i<=8; i++) for (let j=0; j<=8; j++) for (let k=0; k<=4; k++)
      nodes.push({ name: name(i,j,k), coordinates: [i,j,k] });
    for (let i=0; i<8; i++) for (let j=0; j<8; j++) for (let k=0; k<4; k++)
      bricks.push({
        name: `B.${i}.${j}.${k}`,
        nodes: [name(i,j,k),name(i+1,j,k),name(i+1,j+1,k),name(i,j+1,k),
          name(i,j,k+1),name(i+1,j,k+1),name(i+1,j+1,k+1),name(i,j+1,k+1)],
        material: "M",
      });
    const project = {
      name: "Viewport regression", dimensionality: "3D Solid", units: "consistent",
      nodes, bricks, solid_materials: [{name:"M",e_mod:2000,poisson:0.2}],
      supports: [], sections: [], beams: [], cases: [{name:"LOAD",loads:[]}],
    };
    await page.locator("input[type=file]").setInputFiles({
      name:"mesh.osmg.json", mimeType:"application/json",
      buffer: Buffer.from(JSON.stringify({format:"osmg-studio",version:1,project,analysis:{caseName:"LOAD",steps:1}}))
    });
    await page.getByText("405 nodes · 256 elements · 3072 edges", {exact:true}).waitFor();
    const canvas=page.getByLabel("Interactive structural model");
    await page.waitForFunction(() => window.meshFills >= 1536);
    const settle = () => page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    await settle();
    const pixels = () => canvas.evaluate(c=>c.toDataURL());
    const before=await pixels();
    await page.evaluate(() => window.meshFills=0);
    await page.getByLabel("Node N.0.0.0 name", {exact:true}).click();
    await page.getByText("Selected node: N.0.0.0", {exact:true}).waitFor();
    await settle();
    const selectionFills=await page.evaluate(()=>window.meshFills);
    assert.notEqual(await pixels(), before, "Selection must visibly highlight");
    await canvas.press("Escape");
    await settle();
    assert.equal(await pixels(), before, "Clearing selection must restore exact pixels");
    console.log(`256 bricks: ${selectionFills} base face fills on node selection`);
    if (process.env.OSMG_EXPECT_BASELINE) assert.equal(selectionFills,1536);
    else assert.equal(selectionFills,0);
    // Camera moves must still invalidate the cached projection/raster.
    await page.evaluate(() => window.meshFills=0);
    await page.getByRole("button",{name:"XY",exact:true}).click();
    await settle();
    assert.equal(await page.evaluate(()=>window.meshFills),1536);
    assert.notEqual(await pixels(),before);
    console.log("Camera change re-rendered all 1536 faces; restored pixels exactly after clearing selection.");
    // Do not apply extended cache assertions to the historical baseline.
    if (!process.env.OSMG_EXPECT_BASELINE) {
      const width = await canvas.evaluate(c=>c.width);
      const session = await page.context().newCDPSession(page);
      await session.send("Emulation.setDeviceMetricsOverride",{
        width:1440,height:1000,deviceScaleFactor:2,mobile:false,
      });
      // CDP changes DPR without emitting a resize event on headless Chromium.
      await page.evaluate(()=>window.dispatchEvent(new Event("resize")));
      await page.waitForFunction(oldWidth => document.querySelector("canvas").width >= 2*oldWidth-2,width);
      await session.send("Emulation.clearDeviceMetricsOverride");
      await page.evaluate(()=>window.dispatchEvent(new Event("resize")));
      await page.waitForFunction(oldWidth => Math.abs(document.querySelector("canvas").width-oldWidth)<=2,width);
      await page.setViewportSize({width:1200,height:900});
      await page.waitForFunction(oldWidth => document.querySelector("canvas").width !== oldWidth,width);
      await settle();
      // Plan view center projects the five nodes on the middle gridline to
      // the same pixel; depth should pick the highest node.
      const box=await canvas.boundingBox();
      await canvas.click({position:{x:box.width/2,y:box.height/2}});
      await page.getByText("Selected node: N.4.4.4",{exact:true}).waitFor();
      const selectedPixels=await pixels();
      await page.getByRole("menuitem",{name:"Assign",exact:true}).click();
      await page.getByRole("menuitem",{name:"Fixed support to selected node",exact:true}).click();
      await page.getByLabel("Model viewport").getByText(/Restraints/).waitFor();
      await settle();
      assert.notEqual(await pixels(),selectedPixels,"New support must render");
      await page.getByRole("menuitem",{name:"Assign",exact:true}).click();
      await page.getByRole("menuitem",{name:"Nodal load to selected node (inline case)",exact:true}).click();
      await settle();
      const zeroPixels=await pixels();
      await page.getByLabel("N.4.4.4 FX",{exact:true}).fill("100");
      await page.getByLabel("N.4.4.4 FX",{exact:true}).press("Tab");
      await settle();
      assert.notEqual(await pixels(),zeroPixels,"Edited nodal load must render");
      console.log("DPR and window resize invalidation, depth picking, support and load edits verified.");
    }
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode=1; });
