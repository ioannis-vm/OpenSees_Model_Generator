const { chromium } = require("playwright");
const assert = require("node:assert/strict");

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || undefined,
    args: process.env.OSMG_CHROMIUM_ARGS ? JSON.parse(process.env.OSMG_CHROMIUM_ARGS) : undefined,
  });
  try {
    const page = await browser.newPage({ viewport:{width:1440,height:1000} });
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    await page.goto(process.env.OSMG_STUDIO_URL || "http://127.0.0.1:8765/");
    await page.getByRole("button",{name:"Run analysis"}).click();
    await page.getByText(/Analysis completed/).waitFor({timeout:90000});
    await page.getByRole("menuitem",{name:"Define",exact:true}).click();
    await page.getByRole("menuitem",{name:"Mass sources",exact:true}).click();
    assert.equal(await page.locator(".view-status").getByText(/Deformed ·/).count(),0);
    assert.match(await page.locator(".view-status").innerText(),/Dynamic model geometry/);
    await page.getByRole("button",{name:"+ Mass source",exact:true}).click();
    await page.getByLabel("Dynamic definition name").fill("MASS-A");
    await page.getByRole("button",{name:"OK",exact:true}).click();
    await page.getByRole("button",{name:"+ Node mass",exact:true}).click();
    await page.getByLabel("Mass assignment 1 node").selectOption("N2");
    await page.getByLabel("N2 mX").fill("1000");
    await page.getByLabel("N2 mX").press("Tab");
    await page.getByLabel("N2 mZ").fill("1000");
    await page.getByLabel("N2 mZ").press("Tab");
    await page.getByRole("button",{name:"Modal cases",exact:true}).click();
    await page.getByRole("button",{name:"+ Modal case",exact:true}).click();
    await page.getByLabel("Dynamic definition name").fill("MODE-A");
    await page.getByLabel("Modal mass source").selectOption("MASS-A");
    await page.getByLabel("Number of modes").fill("1");
    await page.getByRole("button",{name:"OK",exact:true}).click();
    let response=page.waitForResponse(r=>r.url().endsWith("/api/modal-run"));
    await page.getByRole("button",{name:"Run modal case",exact:true}).click();
    let res=await response;
    assert.ok(res.ok(),await res.text());
    let result=await res.json();
    assert.ok(Math.abs(result.modes[0].period - 2*Math.PI*Math.sqrt(1000/(3*200e9*4e-5/27)))<1e-9);
    await page.getByText("Native modal analysis completed · MODE-A",{exact:true}).waitFor();
    assert.match(await page.getByRole("table",{name:"Modal periods and participating mass"}).innerText(),/100%/);
    await page.getByRole("img",{name:"Normalized modal translation diagram"}).waitFor();
    assert.equal(await page.getByRole("table",{name:"Native eigenvector"}).locator("tbody tr").count(),2);
    await page.getByRole("button",{name:"Response spectra",exact:true}).click();
    await page.getByRole("button",{name:"+ Spectrum case",exact:true}).click();
    await page.getByLabel("Dynamic definition name").fill("SPEC-A");
    await page.getByLabel("Spectrum modal case").selectOption("MODE-A");
    await page.getByLabel("Spectrum excitation direction").selectOption("1");
    await page.getByLabel("Spectrum period and acceleration pairs").fill("0,2\n10,2");
    await page.getByRole("button",{name:"OK",exact:true}).click();
    await page.getByRole("button",{name:"+ Relative displacement",exact:true}).click();
    response=page.waitForResponse(r=>r.url().endsWith("/api/modal-run"));
    await page.getByRole("button",{name:"Run spectrum case",exact:true}).click();
    res=await response;
    assert.ok(res.ok(),await res.text());
    result=await res.json();
    assert.ok(Math.abs(result.spectrum.srss_relative_displacements[0].value - 2000/(3*200e9*4e-5/27))<1e-10);
    await page.getByText("Native spectrum analysis completed · SPEC-A",{exact:true}).waitFor();
    await page.getByRole("table",{name:"Unsigned SRSS nodal peaks"}).waitFor();
    assert.match(await page.getByRole("table",{name:"Within-mode relative displacement peaks"}).innerText(),/0\.00225/);
    await page.getByLabel("Relative 1 DOF").selectOption("2");
    assert.equal(await page.getByRole("table",{name:"Unsigned SRSS nodal peaks"}).count(),0);
    assert.deepEqual(errors,[]);
    console.log("Native Studio dynamic workflows passed.");
  } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exit(1);});
