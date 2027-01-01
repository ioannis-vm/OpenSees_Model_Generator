/** Native element selection and safe nodal assignments through the actual Studio API. */
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || undefined,
    args: process.env.OSMG_CHROMIUM_ARGS ? JSON.parse(process.env.OSMG_CHROMIUM_ARGS) : undefined,
  });
  try {
    const page = await browser.newPage({ viewport:{width:1440,height:1000}, acceptDownloads:true });
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    page.on("dialog", d => void d.accept());
    await page.goto(process.env.OSMG_STUDIO_URL || "http://127.0.0.1:8765/");
    async function saved() {
      const [download] = await Promise.all([
        page.waitForEvent("download"),
        page.getByRole("button",{name:"Save JSON",exact:true}).click(),
      ]);
      return JSON.parse(await fs.readFile(await download.path(),"utf8")).project;
    }
    for (const shell of [true,false]) {
      await page.getByRole("menuitem",{name:"File",exact:true}).click();
      await page.getByRole("menuitem",{name:`Load ${shell?"shell":"solid"} example`,exact:true}).click();
      const original = await saved();
      const top = Math.max(...original.nodes.map(n => n.coordinates[2]));
      const bottom = Math.min(...original.nodes.map(n => n.coordinates[2]));
      const topNames = original.nodes.filter(n => n.coordinates[2]===top).map(n => n.name).sort();
      const bottomNames = original.nodes.filter(n => n.coordinates[2]===bottom).map(n => n.name).sort();
      await page.getByRole("menuitem",{name:"Define",exact:true}).click();
      await page.getByRole("menuitem",{name:"Load patterns…",exact:true}).click();
      await page.getByLabel("Load pattern name").fill("Bulk");
      await page.getByRole("button",{name:"OK",exact:true}).click();

      async function open(z) {
        await page.getByRole("menuitem",{name:"Edit",exact:true}).click();
        await page.getByRole("menuitem",{name:"Batch assign / replicate…",exact:true}).click();
        const dialog = page.getByRole("dialog",{name:"Batch assign / replicate"});
        assert.equal(await dialog.locator('option[value="replicate"]').evaluate(e=>e.disabled), true);
        await dialog.getByRole("button",{name:"Clear selection"}).click();
        await dialog.getByLabel("Elevation filter").selectOption(String(z));
        await dialog.getByRole("button",{name:"Add nodes and horizontal members"}).click();
        return dialog;
      }
      let dialog = await open(bottom);
      await dialog.getByLabel("Replace restraint flags on selected nodes").check();
      for (const dof of (shell ? ["UX","UY","UZ","RX","RY","RZ"] : ["UX","UY","UZ"])) {
        await dialog.getByLabel(dof,{exact:true}).check();
      }
      await dialog.getByRole("button",{name:"Preview model edit"}).click();
      await dialog.getByText(/Validated candidate/).waitFor();
      await dialog.getByRole("button",{name:"Apply model edit"}).click();
      const restrained = await saved();
      for (const node of bottomNames) assert.deepEqual(restrained.supports.find(s=>s.node===node).dofs,Array(shell?6:3).fill(true));
      for (const [mode,value] of [["add",2],["replace",-3],["add",1]]) {
        dialog = await open(top);
        await dialog.getByLabel("Nodal load pattern").selectOption("Bulk");
        await dialog.getByLabel("Load assignment mode").selectOption(mode);
        await dialog.getByLabel("Nodal FZ").fill(String(value));
        await dialog.getByRole("button",{name:"Preview model edit"}).click();
        await dialog.getByText(/Validated candidate/).waitFor();
        await dialog.getByRole("button",{name:"Apply model edit"}).click();
      }
      const edited = await saved();
      const loads = edited.load_patterns.find(p=>p.name==="Bulk").loads;
      assert.equal(loads.length,2*topNames.length);
      for (const node of topNames) assert.deepEqual(loads.filter(l=>l.node===node).map(l=>l.values[2]),[-3,1]);
      assert.deepEqual(edited.shells??[],original.shells??[]);
      assert.deepEqual(edited.bricks??[],original.bricks??[]);
      assert.deepEqual(edited.nodes,original.nodes);
    }
    assert.deepEqual(errors,[]);
    console.log("Native shell/solid bulk elevation selection, correct DOFs, signed Add/Replace, and unchanged topology verified.");
  } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exitCode=1;});
