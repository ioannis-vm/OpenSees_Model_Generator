const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const os = require("node:os");
const path = require("node:path");

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || undefined,
    args: process.env.OSMG_CHROMIUM_ARGS ? JSON.parse(process.env.OSMG_CHROMIUM_ARGS) : undefined,
  });
  const page = await browser.newPage({ viewport: {width: 1440,height: 1000}, acceptDownloads: true });
  const errors = [];
  let request;
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("request", (r) => {
    if (r.url().endsWith("/api/sequence-run")) request = r.postDataJSON();
  });
  const directory = await fs.mkdtemp(path.join(os.tmpdir(),"osmg-sequence-"));
  try {
    await page.goto(process.env.OSMG_STUDIO_URL || "http://127.0.0.1:8765/");
    await page.getByRole("button",{name:"Run analysis"}).click();
    await page.getByText(/Analysis completed/).waitFor({timeout:90000});
    await page.getByRole("menuitem",{name:"Define",exact:true}).click();
    await page.getByRole("menuitem",{name:"Static sequences",exact:true}).click();
    assert.equal(await page.locator(".view-status").getByText(/Deformed ·/).count(),0);
    assert.match(await page.locator(".view-status").innerText(),/Sequence model geometry/);
    await page.getByRole("button",{name:"+ New sequence",exact:true}).click();
    await page.getByLabel("Sequence name").fill("LOAD-PATH");
    await page.getByRole("button",{name:"+ Add stage",exact:true}).click();
    await page.getByRole("button",{name:"Move stage 2 up"}).click();
    await page.getByLabel("Stage 2 load scale").fill("-1");
    await page.getByRole("button",{name:"OK", exact:true}).click();
    await page.getByLabel("Stage 1 steps").fill("2");
    await page.getByLabel("Stage 2 steps").fill("3");
    await page.getByRole("button",{name:"Run sequence",exact:true}).click();
    await page.getByText("LOAD-PATH · Sequence complete",{exact:true}).waitFor({timeout:90000});
    const expected = [{
      name:"LOAD-PATH",
      stages:[{case_name:"GRAVITY",load_scale:1},{case_name:"WIND",load_scale:-1}],
    }];
    assert.deepEqual(request.model.sequence_cases,expected);
    assert.deepEqual(request.steps,[2,3]);
    assert.match(await page.getByLabel("Sequence native total response").innerText(), /-0\.0225/);
    await page.getByRole("button",{name:"Nodal reactions",exact:true}).click();
    assert.match(await page.getByLabel("Sequence native total response").innerText(),/20000/);
    await page.getByRole("button",{name:"Member end actions",exact:true}).click();
    assert.match(await page.getByText("Total native local nodal-end resisting actions at i/j, not section-cut sign convention.").innerText(),/native local/);
    await page.getByRole("button",{name:"Inspect stage 1"}).click();
    assert.match(await page.getByText("Earlier held cases: none.").innerText(),/none/);
    const download = page.waitForEvent("download");
    await page.getByRole("button",{name:"Save JSON"}).click();
    const file = path.join(directory,"sequence.json");
    await (await download).saveAs(file);
    const saved = JSON.parse(await fs.readFile(file,"utf8"));
    assert.deepEqual(saved.project.sequence_cases,expected);
    assert.equal(Object.hasOwn(saved.project.sequence_cases[0],"steps"),false);
    assert.equal(Object.hasOwn(saved.project.sequence_cases[0],"result"),false);
    await page.getByRole("button",{name:"Edit sequence…",exact:true}).click();
    await page.getByLabel("Stage 2 load scale").fill("-2");
    await page.getByRole("button",{name:"OK",exact:true}).click();
    assert.equal(await page.getByLabel("Sequence native total response").count(),0);
    await page.getByRole("button",{name:"Undo model edit"}).click();
    assert.equal(await page.getByLabel("Sequence native total response").count(),0);
    // Native overflow after gravity: retain the converged first stage;
    // never present the unexecuted third stage as a zero or final result.
    saved.project.cases.push({name:"Extreme",loads:[{node:"N2",values:[1e308,0,0]}]});
    saved.project.sequence_cases[0].stages.splice(1,0,{case_name:"Extreme",load_scale:1});
    const partial = path.join(directory,"partial.json");
    await fs.writeFile(partial,JSON.stringify(saved));
    page.once("dialog",(d)=>void d.accept());
    await page.locator("input[type=file]").setInputFiles(partial);
    await page.getByRole("menuitem",{name:"Define",exact:true}).click();
    await page.getByRole("menuitem",{name:"Static sequences",exact:true}).click();
    await page.getByLabel("Stage 1 steps").fill("1");
    await page.getByLabel("Stage 2 steps").fill("1");
    await page.getByLabel("Stage 3 steps").fill("1");
    await page.getByRole("button",{name:"Run sequence",exact:true}).click();
    await page.getByText(/Sequence failed — partial results only/).waitFor({timeout:90000});
    assert.match(await page.getByLabel("Sequence stage status").innerText(),/Not run/);
    await page.getByRole("button",{name:"Inspect stage 1"}).click();
    assert.equal(await page.getByLabel("Sequence native total response").count(),1);
    await page.getByRole("button",{name:"Inspect stage 3"}).click();
    assert.equal(await page.getByLabel("Sequence native total response").count(),0);
    assert.match(await page.getByText("This stage was not run; no response is available.").innerText(),/not run/);
    assert.deepEqual(errors,[]);
    console.log("Native retained-state sequence UI pass");
  } finally {
    await browser.close();
    await fs.rm(directory,{recursive:true,force:true});
  }
})().catch((e)=>{console.error(e);process.exitCode=1;});
