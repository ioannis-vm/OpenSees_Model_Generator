/** Native mesh preview, exact API output, cancel, and atomic undo. */
const {chromium}=require("playwright");
const assert=require("node:assert/strict");
const fs=require("node:fs/promises");
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROMIUM_EXECUTABLE_PATH||undefined,args:process.env.OSMG_CHROMIUM_ARGS?JSON.parse(process.env.OSMG_CHROMIUM_ARGS):undefined});
 try{
  const page=await browser.newPage({viewport:{width:1440,height:1000},acceptDownloads:true});
  const errors=[];page.on("pageerror",e=>errors.push(e.message));page.on("dialog",d=>void d.accept());
  await page.goto(process.env.OSMG_STUDIO_URL||"http://127.0.0.1:8765/");
  async function saved(){
    const [download]=await Promise.all([page.waitForEvent("download"),page.getByRole("button",{name:"Save JSON",exact:true}).click()]);
    return JSON.parse(await fs.readFile(await download.path(),"utf8")).project;
  }
  for(const shell of [true,false]){
    await page.getByRole("menuitem",{name:"File",exact:true}).click();
    await page.getByRole("menuitem",{name:`Load ${shell?"shell":"solid"} example`,exact:true}).click();
    const original=await saved();
    async function open(){
      await page.getByRole("menuitem",{name:"Define",exact:true}).click();
      await page.getByRole("menuitem",{name:"Native structured mesh…",exact:true}).click();
      return page.getByRole("dialog",{name:"Native structured mesh"});
    }
    let dialog=await open();
    await dialog.getByLabel("Origin X",{exact:true}).fill("5");
    await dialog.getByRole("button",{name:"Preview mesh",exact:true}).click();
    await dialog.getByText(`Validated preview: ${shell?9:27} new nodes, 0 reused nodes, ${shell?4:8} elements.`,{exact:false}).waitFor();
    await dialog.getByRole("button",{name:"Cancel",exact:true}).click();
    assert.deepEqual(await saved(),original);
    dialog=await open();
    await dialog.getByLabel("Origin X",{exact:true}).fill("5");
    await dialog.getByRole("button",{name:"Preview mesh",exact:true}).click();
    await dialog.getByRole("button",{name:"Apply mesh",exact:true}).click();
    const model=await saved();
    assert.equal(model.nodes.length,original.nodes.length+(shell?9:27));
    assert.equal((shell?model.shells:model.bricks).length,(shell?original.shells:original.bricks).length+(shell?4:8));
    assert.deepEqual(model.supports,original.supports);
    const cases=m=>m.cases.map(c=>({name:c.name,loads:c.loads,member_loads:c.member_loads??[],pattern_factors:c.pattern_factors??{}}));
    assert.deepEqual(cases(model),cases(original));
    await page.getByRole("button",{name:"Undo model edit"}).click();
    assert.deepEqual(await saved(),original);
    dialog=await open();
    await dialog.getByLabel("Origin X",{exact:true}).fill("1");
    await dialog.getByRole("button",{name:"Preview mesh",exact:true}).click();
    await dialog.getByText(/Coincident existing node/).waitFor();
    await dialog.getByLabel("Reuse existing exactly coincident, unambiguous nodes").check();
    await dialog.getByRole("button",{name:"Preview mesh",exact:true}).click();
    await dialog.getByText(`Validated preview: ${shell?8:25} new nodes, ${shell?1:2} reused nodes, ${shell?4:8} elements.`,{exact:false}).waitFor();
    await dialog.getByRole("button",{name:"Cancel",exact:true}).click();
    assert.deepEqual(await saved(),original);
  }
  assert.deepEqual(errors,[]);
  console.log("Shell/solid mesh preview, pure API, cancel, apply and undo verified.");
 }finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
