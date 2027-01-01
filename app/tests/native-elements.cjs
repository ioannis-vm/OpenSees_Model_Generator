/** Real native shell and solid solves, result inspection and model-only undo. */
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");

async function downloadText(page, button) {
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    button.click(),
  ]);
  return fs.readFile(await download.path(), "utf8");
}
function close(actual, expected) {
  assert.ok(Math.abs(actual - expected) < 1e-8, `${actual} != ${expected}`);
}
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || undefined,
    args: process.env.OSMG_CHROMIUM_ARGS ? JSON.parse(process.env.OSMG_CHROMIUM_ARGS) : undefined,
  });
  try {
    const page = await browser.newPage({viewport:{width:1440,height:1000},acceptDownloads:true});
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    page.on("dialog",dialog=>void dialog.accept());
    await page.goto(process.env.OSMG_STUDIO_URL || "http://127.0.0.1:8765/");
    for (const shell of [true,false]) {
      const kind=shell?"shell":"solid", type=shell?"ShellMITC4":"stdBrick";
      await page.getByRole("menuitem",{name:"File",exact:true}).click();
      await page.getByRole("menuitem",{name:`Load ${kind} example`,exact:true}).click();
      // Recreate the actual native element from ordered existing nodes.
      await page.getByRole("menuitem",{name:"Define",exact:true}).click();
      await page.getByRole("menuitem",{name:"Native elements…",exact:true}).click();
      const createDialog=page.getByRole("dialog",{name:"Native elements"});
      await createDialog.getByRole("button",{name:"Remove element",exact:true}).click();
      await createDialog.getByRole("button",{name:shell?"Add shell":"Add brick",exact:true}).click();
      await createDialog.getByLabel("Element 1 name",{exact:true}).fill("Panel");
      for(let i=0;i<(shell?4:8);i++) {
        await createDialog.getByLabel(`Element 1 node ${i+1}`,{exact:true}).selectOption("N"+i);
      }
      await createDialog.getByRole("button",{name:"Apply model edit",exact:true}).click();
      await createDialog.waitFor({state:"hidden"});
      await page.getByRole("button",{name:/Nodes [0-9]+/}).click();
      const renamed=shell?"N2":"N4";
      const nodeName=page.getByLabel(`Node ${renamed} name`,{exact:true});
      await nodeName.fill("TopCorner");
      await nodeName.press("Tab");
      await page.getByLabel("Node TopCorner name",{exact:true}).waitFor();
      await page.getByRole("button",{name:"Delete TopCorner",exact:true}).click();
      await page.getByRole("alert").filter({hasText:"Remove members, native elements"}).waitFor();
      const [response] = await Promise.all([
        page.waitForResponse(r=>r.url().endsWith("/api/analyze") && r.request().method()==="POST",{timeout:90000}),
        page.getByRole("button",{name:"Run analysis"}).click(),
      ]);
      assert.equal(response.status(),200,await response.text());
      const result=await response.json();
      const requested=response.request().postDataJSON();
      await page.getByText(/Analysis completed/).waitFor({timeout:90000});
      const native=result.model.elements.find(e=>e.type===type);
      assert.ok(native);
      assert.ok(native.nodes.includes("TopCorner"));
      assert.ok(!native.nodes.includes(renamed));
      const top=requested.nodes.filter(n=>n.coordinates[2]>0).map(n=>n.name);
      assert.equal(top.length,shell?2:4);
      const last=result.steps.at(-1);
      assert.deepEqual(last.member_forces,{});
      assert.equal(result.steps.length,requested.steps);
      for(const node of top) {
        close(last.displacements[node][2],shell?0.005:0.001);
        close(last.element_nodal_actions[native.name][node][2],shell?0.5:0.25);
      }
      await page.getByRole("button",{name:"Native element nodal actions",exact:true}).click();
      const results=page.getByLabel("Native element nodal actions",{exact:true}).first();
      await results.waitFor();
      assert.match(await results.innerText(),/global element nodal resisting forces/i);
      const header=results.locator("thead");
      assert.match(await header.innerText(),/FX.*FY.*FZ/s);
      if(shell) assert.match(await header.innerText(),/MX.*MY.*MZ/s);
      else assert.doesNotMatch(await header.innerText(),/MX|MY|MZ/);
      const rows=results.locator("tbody tr");
      assert.equal(await rows.count(),shell?4:8);
      for(const node of top) {
        const row=rows.filter({has:page.getByRole("cell",{name:node,exact:true})});
        assert.equal(await row.count(),1);
        close(Number(await row.locator("td").nth(5).innerText()),shell?0.5:0.25);
      }
      await rows.first().click();
      assert.equal(await page.getByRole("button",{name:"Member diagram",exact:true}).isEnabled(),false);
      // The selected object remains a native element; its result cannot be mistaken for a frame diagram.
      const csv=await downloadText(page,page.getByRole("button",{name:"Export CSV",exact:true}));
      assert.match(csv.split("\r\n")[0],/"node_name"/);
      assert.match(csv,/Native global element nodal resisting forces/);
      assert.equal(csv.split("\r\n").filter(Boolean).length,(shell?4:8)+1);
      const record=JSON.parse(await downloadText(page,page.getByRole("button",{name:"Analysis JSON",exact:true})));
      assert.equal(record.response.provenance.input_sha256,result.provenance.input_sha256);
      assert.deepEqual(record.response.steps.at(-1).element_nodal_actions,last.element_nodal_actions);
      // Inspect actual native integration-point demands and export every raw component.
      const responseMap=last[shell?"shell_point_responses":"brick_point_responses"];
      const points=responseMap[native.name];
      assert.equal(points.length,shell?4:8);
      for (const [label,field,component,index,expected] of shell
        ? [["Shell section resultants","resultants","N22",1,1],["Shell section deformations","deformations","eps22",1,0.0025]]
        : [["Brick stresses","stresses","Szz",2,1],["Brick strains","strains","epszz",2,0.0005]]) {
        await page.getByRole("button",{name:label,exact:true}).click();
        const panel=page.getByLabel(label,{exact:true});
        await panel.waitFor();
        await panel.getByLabel("Selected element only",{exact:true}).check();
        assert.equal(await panel.getByRole("button",{name:"Previous page",exact:true}).isEnabled(),false);
        assert.equal(await panel.getByRole("button",{name:"Next page",exact:true}).isEnabled(),false);
        assert.match(await panel.getByRole("status").innerText(),/CSV exports all/);
        const pointRows=panel.locator("tbody tr");
        assert.equal(await pointRows.count(),points.length);
        for (const [i,point] of points.entries()) {
          assert.equal(point.point,i+1);
          close(point[field][index],expected);
          const row=pointRows.nth(i);
          assert.equal(Number(await row.locator("td").nth(1).innerText()),i+1);
          close(Number(await row.locator("td").nth(index+2).innerText()),expected);
        }
        const pointCsv=await downloadText(page,page.getByRole("button",{name:"Export CSV",exact:true}));
        assert.match(pointCsv,/"integration_point","convention","component","component_unit","value"/);
        assert.ok(pointCsv.includes(`"${component}"`));
        assert.equal(pointCsv.split("\r\n").filter(Boolean).length,1+points.length*(shell?8:6));
        await panel.getByLabel("Selected element only",{exact:true}).uncheck();
      }
      await page.getByRole("menuitem",{name:"Define",exact:true}).click();
      await page.getByRole("menuitem",{name:"Native elements…",exact:true}).click();
      const dialog=page.getByRole("dialog",{name:"Native elements"});
      const modulus=dialog.getByLabel("Property 1 E",{exact:true});
      assert.equal(Number(await modulus.inputValue()),2000);
      await modulus.fill("4000");
      await dialog.getByRole("button",{name:"Apply model edit",exact:true}).click();
      await dialog.waitFor({state:"hidden"});
      await page.getByRole("button",{name:"Undo model edit"}).click();
      await page.getByRole("menuitem",{name:"Define",exact:true}).click();
      await page.getByRole("menuitem",{name:"Native elements…",exact:true}).click();
      assert.equal(Number(await dialog.getByLabel("Property 1 E",{exact:true}).inputValue()),2000);
      await dialog.getByRole("button",{name:"Cancel",exact:true}).click();
      assert.equal(await page.getByLabel("Native element nodal actions",{exact:true}).count(),0);
    }
    assert.deepEqual(errors,[]);
    console.log("Native ShellMITC4/stdBrick patch solves, inspection, CSV/JSON and undo passed.");
  } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exitCode=1});
