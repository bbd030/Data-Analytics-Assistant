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
