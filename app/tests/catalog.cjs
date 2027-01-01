const { chromium } = require("playwright");
const assert = require("node:assert/strict");

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || undefined,
    args: process.env.OSMG_CHROMIUM_ARGS ? JSON.parse(process.env.OSMG_CHROMIUM_ARGS) : undefined,
  });
  try {
    const page = await browser.newPage({ viewport: {width: 1440,height: 1000} });
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    await page.goto(process.env.OSMG_STUDIO_URL || "http://127.0.0.1:8765/");
    const open = async () => {
      await page.getByRole("menuitem", {name:"Define",exact:true}).click();
      await page.getByRole("menuitem", {name:"Import W-shape from catalog…",exact:true}).click();
    };
    const fill = async () => {
      await page.getByLabel("Catalog shape").selectOption("W14X90");
      await page.getByLabel("New section name").fill("W14-preview");
      await page.getByLabel("Young modulus E").fill("200000000000");
      await page.getByLabel("Shear modulus G").fill("77000000000");
      await page.getByLabel("Major inertia axis").selectOption("local_z");
      await page.getByRole("button",{name:"Preview properties"}).click();
      await page.getByLabel("Converted section properties").waitFor();
    };
    await open();
    await fill();
    await page.getByRole("button",{name:"Cancel", exact:true}).click();
    assert.equal(await page.getByRole("dialog").count(),0);
    await open();
    await fill();
    await page.getByLabel("Major inertia axis").selectOption("local_y");
    await page.getByRole("button",{name:"OK",exact:true}).click();
    await page.getByRole("alert").filter({hasText:"Preview the current properties"}).waitFor();
    await page.getByRole("button",{name:"Preview properties"}).click();
    await page.getByLabel("Converted section properties").waitFor();
    await page.getByRole("button",{name:"OK",exact:true}).click();
    await page.getByLabel("W14-preview E", {exact:true}).waitFor();
    assert.equal(await page.getByLabel("W14-preview E",{exact:true}).inputValue(),"200000000000");
    await page.getByRole("button",{name:"Undo model edit",exact:true}).click();
    await page.getByLabel("W14-preview E",{exact:true}).waitFor({state:"detached"});
    assert.deepEqual(errors,[]);
    console.log("Native catalog API preview, explicit axis, invalidation, cancel, one-transaction import and undo passed.");
  } finally { await browser.close(); }
})().catch((e)=>{console.error(e);process.exitCode=1;});
