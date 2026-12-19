const shots=process.env.ANALYTICS_SHOTS || "data/";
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
    // Delay the last script so a fast upload cannot hide a startup order regression.
    await page.route("**/web/results.js",async route=>{
      await new Promise(resolve=>setTimeout(resolve,500));
      await route.continue();
    });
    await page.goto("http://127.0.0.1:"+process.argv[2]);
    await at("#preview td").first().waitFor();
    assert.equal(await at("#preview tbody tr").count(),5);
    assert.equal(await at("#target").inputValue(),"label",await at("#notice").textContent());
    await click("#config");
    const fixtureUrl="http://127.0.0.1:"+process.argv[3]+"/v1";
    const savedConfig=()=>page.evaluate(()=>JSON.parse(localStorage.getItem("yibiao.model")||"{}"));
    await at("#base").fill(fixtureUrl+"?token=invalid");
    await at("#model").fill("fixture");
    await at("#key").fill("mock");
    await at("#remember").check();
    await click("#test");
    await at("#test:enabled").waitFor();
    assert.deepEqual(await savedConfig(),{},"Rejected settings must not be saved");
    await at("#base").fill(fixtureUrl);
    assert.equal(await at("#key").inputValue(),"");
    await at("#key").fill("mock");
    await at("#remember").check();
    await click("#test");
    await at("#result.ok").waitFor();
    assert.equal((await savedConfig()).api_key,"mock");
    await at("#remember").uncheck();
    assert.equal((await savedConfig()).api_key||"","","Forgetting a key must not require a second connection test");
    assert.equal((await savedConfig()).base_url,fixtureUrl);
    await click("#close");
    const requests=[];
    page.on("request",r=>{
      if(r.url().endsWith("/api/ask")) requests.push(r.postDataJSON());
      if(r.url().endsWith("/api/progress")) errors.push("unexpected polling");
    });
    const interruptNext=()=>page.evaluate(()=>{
      const original=window.fetch;
      window.fetch=async(...args)=>{
        if(args[0]!=="/api/ask") return original(...args);
        window.fetch=original;
        const controller=new AbortController();
        window.disconnect=()=>controller.abort();
        return original(args[0],{...args[1],signal:controller.signal});
      };
    });
    await interruptNext();
    await at("#question").fill("预览数据");
    await click("#send");
    await at("article .planning").waitFor();
    assert(await at("#send").isDisabled());
    await page.screenshot({path:shots+"stream.png"});
    await page.evaluate(()=>window.disconnect());
    await at("#send:enabled").waitFor();
    assert.equal(requests.length,2);
    assert.deepEqual(requests[1],{session_id:requests[0].session_id,job_id:requests[0].stream_id});
    assert.match(await at("article").textContent(),/理解需求.*选择工具.*执行计算.*生成结论/s);
    await click("#synthetic");
    await at("article").waitFor({state:"detached"});
    await click("#params");
    await at("#position").fill("3");
    await click("#apply");
    await send("检查数据");
    await send("继续分层划分");
    assert.match(await at("#conditions").textContent(),/样本 3$/);
    assert.match(await at("#history").innerText(),/训练集 48 条/);
    assert.match(await at("#history").innerText(),/复用 1 步/);
    assert.equal(await at(".answer h3").count(),2);
    assert.equal(await at(".answer table").count(),1);
    assert.equal(await at(".answer strong").first().textContent(),"60");
    assert(await page.evaluate(()=>{
      const attack='<img src="https://invalid.example/x" onerror="alert(1)"> **改写** [链接](javascript:alert(1)) | {{0}}';
      const node=conclusion({answer:attack,results:{split:{test_rows:attack,overlap_rows:1}}});
      return node.querySelector("li").textContent===attack &&
        node.querySelector("td:last-child").textContent===attack &&
        node.querySelector("blockquote") && !node.querySelector("a,img,script,strong");
    }));
    await page.screenshot({path:shots+"after.png"});
    await click("#memoryOpen");
    await at("#memItems button").filter({hasText:"记住"}).click();
    await at("#memItems button").filter({hasText:"复用"}).waitFor();
    await at("#memValue").fill("蓝色");
    await click("#memEdit button");
    await at("#memItems span").filter({hasText:"蓝色"}).waitFor();
    await at("#memQuery").fill("划分训练集和测试集");
    await click("#memSearch button:first-of-type");
    await at("#memNotice").filter({hasText:/BGE/}).waitFor();
    if(process.env.REQUIRE_BGE){
      assert.match(await at("#memNotice").textContent(),/BGE · Milvus/);
      assert.match(await at("#memItems").textContent(),/相似度/);
    }
    await page.screenshot({path:shots+"memory.png"});
    await click("#memAll");
    await at("#memItems span").filter({hasText:"蓝色"}).waitFor();
    await at("#memItems .memRow").filter({hasText:"蓝色"}).getByText("删除").click();
    await at("#memItems span").filter({hasText:"蓝色"}).waitFor({state:"detached"});
    await click("#memClose");
    await at("article:last-child > details").first().locator("summary").first().click();
    await at("article:last-child ol").evaluate(node=>node.parentElement.scrollIntoView({block:"start"}));
    await page.screenshot({path:shots+"timeline.png"});
    await click("#params");
    await at("#folds").fill("2");
    for(const name of ["max_depth","learning_rate","n_estimators"]) {
      for(const box of (await at("input[name="+name+"]").all()).slice(1)) await box.uncheck();
    }
    await click("#apply");
    await at("#suggestions").getByText("完整流程",{exact:true}).click();
    assert.match(await at("#question").inputValue(),/完整流程/);
    await click("#send");
    await at("#send:enabled").waitFor({timeout:90000});
    const full=at("article").nth(2);
    assert.equal(await full.locator("details[data-tool]").count(),8);
    assert.equal(await full.locator(".answer strong").first().textContent(),"100.00%");
    assert.match(await full.locator("[data-tool=report]").textContent(),/100.00%/);
    assert.match(await full.locator("details[data-tool=shap]").textContent(),/原表第 3 条/);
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
    await send("SHAP 第 4 条");
    assert.match(await at("#conditions").textContent(),/样本 4$/);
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
    await at("article .planning").waitFor();
    await at("#sheet").selectOption("每日汇总");
    await page.waitForTimeout(2500);
    assert.equal(await at("article").count(),0);
    assert.equal(await at("#preview tbody tr").count(),3);
    await interruptNext();
    const before=requests.length;
    await at("#question").fill("画接诊量红色直方图");
    await click("#send");
    await at("article .computing").waitFor();
    await page.evaluate(()=>window.disconnect());
    await at("#send:enabled").waitFor();
    assert.equal(requests.length,before+2);
    assert.deepEqual(requests.at(-1),{session_id:requests[before].session_id,job_id:requests[before].stream_id});
    assert.equal(await at(".computing").count(),1);
    await at("figure img:visible").waitFor();
    assert.equal(await at(".answer strong").textContent(),"31");
    const redPixels=await at("figure img:visible").evaluate(async img=>{
      await img.decode();
      const canvas=document.createElement("canvas");
      canvas.width=img.naturalWidth;
      canvas.height=img.naturalHeight;
      const ctx=canvas.getContext("2d");
      ctx.drawImage(img,0,0);
      const pixels=ctx.getImageData(0,0,canvas.width,canvas.height).data;
      let count=0;
      for(let i=0;i<pixels.length;i+=4)
        if(pixels[i]>245 && pixels[i+1]<10 && pixels[i+2]<10) count++;
      return count;
    });
    assert.ok(redPixels>1000,"Expected red histogram bars");
    console.log("Red histogram pixels",redPixels);
    assert.equal(await at(".answer img").count(),0);
    assert.equal(await at(".attempt pre").textContent(),"31.0\n");
    await page.screenshot({path:shots+"python-chart.png"});
    await send("按日期分组求和接诊量");
    const last=at("article:last-child");
    assert.equal(await last.locator(".retry").count(),1);
    assert.equal(await last.locator(".computing pre").count(),2);
    assert.match(await last.textContent(),/KeyError.*成功.*周一/s);
    for(const selector of ["h3","strong","li","table"]) {
      assert.ok(await last.locator(".answer "+selector).count(),selector);
    }
    assert.match(await last.locator(".answer table").first().textContent(),/结果行数3/);
    for(const stage of ["understanding","generating","computing","concluding"]) {
      assert.ok(await last.locator("."+stage).count(),stage);
    }
    await page.screenshot({path:shots+"python-recovery.png"});
    await send("换成柱状图");
    await last.locator("figure img").first().waitFor();
    assert.match(await last.textContent(),/plt.bar/);
    await page.screenshot({path:shots+"follow-up.png"});
    await send("接诊量中位数");
    assert.equal(await last.locator(".retry").count(),3);
    assert.match(await last.textContent(),/3 次纠错均失败/);
    await send("画接诊量散点图");
    assert.match(await last.textContent(),/安全策略拒绝/);
    assert.equal(await last.locator(".retry").count(),0);
    await send("计算接诊量标准差");
    assert.match(await last.textContent(),/隔离执行超时/);
    assert.equal(await last.locator(".retry").count(),0);
    await at("#question").fill("画接诊量直方图");
    await click("#send");
    await last.locator(".computing").waitFor();
    await at("#sheet").selectOption("门诊记录");
    await page.waitForFunction(()=>!document.querySelector("article"));
    await page.waitForTimeout(3500);
    assert.equal(await at("article,figure").count(),0);
    await at("#file").setInputFiles({name:"sample.csv",mimeType:"text/csv",
      buffer:Buffer.from("x,y,z\n<img>,-0.00000123456,0.0001\n")});
    await page.getByText("sample.csv").waitFor();
    assert.equal(await at("#preview img").count(),0);
    assert.deepEqual(await at("#stats tbody td:nth-child(3)").allTextContents(),["-1.2346e-6","0.0001"]);
    await send("刚才那个");
    assert.match(await last.textContent(),/没有可复用/);
    await page.setViewportSize({width:375,height:812});
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    assert.deepEqual(errors,[]);
    console.log("Chrome smoke passed");
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
