const {chromium}=require("playwright");
const assert=require("node:assert/strict");
(async()=>{
  const browser=await chromium.launch({channel:"chrome"});
  try {
    const page=await browser.newPage({viewport:{width:1440,height:930}});
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    const at=s=>page.locator(s), click=s=>at(s).click();
    const send=async q=>{
      await at("#question").fill(q);
      await click("#send");
      await at("#send:enabled").waitFor({timeout:90000});
    };
    await page.goto("http://127.0.0.1:"+process.argv[2]);
    await at("#preview td").first().waitFor();
    assert.equal(await at("#preview tbody tr").count(),5);
    assert.equal(await at("#target").inputValue(),"label");
    await click("#config");
    await at("#base").fill("http://127.0.0.1:"+process.argv[3]+"/v1");
    await at("#model").fill("fixture");
    await at("#key").fill("mock");
    await click("#test");
    await at("#result.ok").waitFor();
    await click("#close");
    await send("检查数据");
    await send("继续分层划分");
    assert.match(await at("#history").innerText(),/训练集 48 条/);
    assert.match(await at("#history").innerText(),/复用 1 步/);
    await click("#params");
    await at("#folds").fill("2");
    for(const name of ["max_depth","learning_rate","n_estimators"]) {
      for(const box of (await at("input[name="+name+"]").all()).slice(1)) await box.uncheck();
    }
    await click("#apply");
    await send("完整流程");
    const full=at("article").nth(2);
    assert.equal(await full.locator("details[data-tool]").count(),8);
    assert.match(await full.locator("[data-tool=report]").textContent(),/100.00%/);
    for(const key of ["rfecv","confusion","roc","shap"]) {
      await full.locator("details[data-tool="+key+"] summary").click();
    }
    await page.waitForFunction(()=>document.querySelectorAll("figure img").length===7 &&
      [...document.querySelectorAll("figure img")].every(img=>img.naturalWidth>0));
    for(const fig of await full.locator("figure").all()) {
      for(const ext of ["PNG","PDF"]) {
        const pending=page.waitForEvent("download");
        await fig.getByText(ext,{exact:true}).click();
        const file=await pending;
        const data=require("node:fs").readFileSync(await file.path());
        assert.equal(data.subarray(0,4).toString("hex"),ext==="PNG"?"89504e47":"25504446");
      }
    }
    await send("SHAP 第 3 条");
    assert.equal(await full.locator("figure").count(),3);
    assert.match(await at("article:last-child").textContent(),/复用 4 步/);
    await click("#params");
    await at("#seed").fill("123");
    await click("#apply");
    await send("检查数据");
    assert.equal(await at("figure").count(),0);
    await send("诊疗");
    await click("article:last-child button");
    assert.equal(await at("#question").inputValue(),"诊疗");
    await click("#demo");
    await at("#sheet option").nth(1).waitFor({state:"attached"});
    await at("#question").fill("预览数据");
    await click("#send");
    await at("#sheet").selectOption("每日汇总");
    await page.waitForTimeout(2500);
    assert.equal(await at("article").count(),0);
    assert.equal(await at("#preview tbody tr").count(),3);
    await at("#file").setInputFiles({name:"sample.csv",mimeType:"text/csv",buffer:Buffer.from("x,y\n<img>,1\n")});
    await page.getByText("sample.csv").waitFor();
    assert.equal(await at("#preview img").count(),0);
    await page.setViewportSize({width:375,height:812});
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    assert.deepEqual(errors,[]);
    console.log("Chrome smoke passed");
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
