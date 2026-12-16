const tasks = {
  inspect:["数据检查","检查数据概况、类别分布、缺失和重复。"],
  split:["分层划分","对标签编码，按标签分层划分训练集和测试集。"],
  rfecv:["特征筛选","在训练集用随机森林做 RFECV，绘制交叉验证准确率折线图。"],
  train:["模型训练","用入选特征训练 XGBoost，网格搜索并输出最优参数。"],
  report:["分类报告","输出测试集分类报告、准确率和召回率最低的类别。"],
  confusion:["混淆矩阵","绘制混淆矩阵，分析最多的误判方向。"],
  roc:["ROC 曲线","绘制各类别和宏平均 ROC 曲线，输出 AUC。"],
  shap:["SHAP 解释","绘制全表 SHAP 特征贡献图和各类别样本瀑布图。"],
  all:["完整流程","执行完整流程，从数据检查、分层划分、RFECV、XGBoost 训练到分类报告、混淆矩阵、ROC 和 SHAP。"]
};
const choices = {n_estimators:[100,200,300], max_depth:[3,4,5,6], learning_rate:[0.01,0.02,0.05,0.1]};
const sizes = grid => Object.values(grid).reduce((n,a)=>n*a.length,1);
const defaults = {seed:42,test_size:0.2,folds:5,grid:choices};
let params, position, loading, busy, profile, lastPlan;
const historyBox = $("history");
function action(title, fn) {
  const b = el("button",title);
  b.type="button"; b.onclick=fn;
  return b;
}
function draft(q) {
  $("question").value=q;
  $("question").focus();
}
function lockControls() {
  for (const id of ["target","send","params","question","config"]) {
    $(id).disabled = loading || busy || (!profile?.rows && id!=="config");
  }
  $("send").textContent=busy?"分析中…":"发送问题";
  document.querySelectorAll("#history button, #suggestions button").forEach(b=>b.disabled=busy||loading);
}
function summary(p) {
  return "种子 "+p.seed+" · 测试集 "+ +(p.test_size*100).toFixed(6)+"% · "+p.folds+" 折 · "+sizes(p.grid)+" 组网格";
}
function refresh() {
  const target=$("target").value;
  $("conditions").textContent=summary(params)+" · 样本 "+position;
  const ready=target && profile.fields.length>1 && profile.fields.every(f=>
    !f.missing && (f.name===target || profile.stats.some(s=>s["字段"]===f.name)));
  $("suggestions").replaceChildren();
  if (!ready) $("suggestions").append(el("small",target?"训练需无缺失、数值特征和离散标签。":"选择目标列后可查看分类任务。"));
  for (const [id,[name,q]] of Object.entries(tasks)) {
    if (ready || id==="inspect") $("suggestions").append(action(name,()=>draft(
      id==="shap"?q.replace("样本","第 "+position+" 条样本"):q)));
  }
}
function resetAnalysis(d) {
  profile=d; busy=false; params=defaults; position=2; lastPlan=null;
  $("target").replaceChildren(new Option("仅检查数据",""),...d.fields.map(f=>new Option(f.name,f.name)));
  if (currentDemo(d)) $("target").value="label";
  $("question").value="";
  const welcome=el("div","","welcome");
  welcome.append(el("h3","从检查数据开始"),el("p","选择下方任务可编辑提问。模型负责选择工具，本机计算并绘图。后续提问会复用已完成的步骤。"),
    el("p","首次提问请先配置模型。请求评价或解释时会自动补齐训练步骤。"));
  historyBox.replaceChildren(welcome);
  refresh();
}
function currentDemo(d) {
  return d.sheet==="CSV" && d.rows===60 && d.fields.map(f=>f.name).join(",")==="signal,noise,label";
}
$("target").onchange=refresh;
for (const [name,values] of Object.entries(choices)) {
  const group=el("fieldset","");
  group.append(el("legend",({n_estimators:"树数",max_depth:"最大深度",learning_rate:"学习率"})[name]));
  for (const v of values) {
    const label=el("label",""), box=el("input","");
    box.type="checkbox"; box.name=name; box.value=v;
    label.append(box,String(v)); group.append(label);
  }
  $("grid").append(group);
}
function gridValues() {
  const form=new FormData($("training"));
  return Object.fromEntries(Object.keys(choices).map(k=>[k,form.getAll(k).map(Number)]));
}
$("grid").onchange=()=>{
  const n=sizes(gridValues());
  $("count").textContent=n?"共 "+n+" 组参数":"每项至少选择一个值。";
  $("apply").disabled=!n;
};
$("params").onclick=()=>{
  for(const k of ["seed","test_size","folds"]) $(k).value=params[k];
  $("position").value=position;
  for(const box of $("grid").querySelectorAll("input")) box.checked=params.grid[box.name].includes(+box.value);
  $("grid").onchange();
  $("options").showModal();
};
$("cancel").onclick=()=>$("options").close();
$("training").onsubmit=e=>{
  e.preventDefault();
  params={seed:+$("seed").value,test_size:+$("test_size").value,folds:+$("folds").value,grid:gridValues()};
  position=+$("position").value;
  refresh(); $("options").close();
};
const jsonPost=(path,body)=>post("/api/"+path,JSON.stringify(body),{"Content-Type":"application/json"});
const seconds=ms=>(ms/1000).toFixed(1)+" 秒";
function showEvents(box,job) {
  const lines=job.events.map(e=>{
    const step=e.tool?tasks[e.tool][0]:"";
    const label={planning:"规划任务",plan:"计划已确认",started:"开始",completed:"完成",reused:"复用",failed:"失败"}[e.type];
    return el("li",seconds(e.elapsed_ms)+"　"+label+" "+step,e.type);
  });
  box.replaceChildren(...lines);
}
function fold(label) {
  const d=el("details","");
  d.append(el("summary",label));
  return d;
}
function acceptPlan(plan,turn) {
  const p=plan.parameters;
  params=p; position=plan.sample_position;
  if(plan.target) {
    $("target").value=plan.target;
    $("target").options[0].disabled=true;
  }
  lastPlan=plan;
  refresh();
  const info=fold("生效参数与工具计划");
  info.append(el("p","目标列 "+(plan.target??"未选择")+" · "+summary(p)+" · 样本 "+position),
    el("p",plan.tools.map(k=>tasks[k][0]).join(" → ")),
    el("p","树数 "+p.grid.n_estimators+"　深度 "+p.grid.max_depth+"　学习率 "+p.grid.learning_rate));
  turn.append(info);
}
function resultsView(turn,job) {
  turn.append(el("div",job.answer,"answer"));
  const details=fold("查看计算结果");
  details.append(el("pre",JSON.stringify(job.results,(k,v)=>k==="artifacts"?undefined:v,2)));
  turn.append(details);
}
async function analyze(question,config) {
  const sid=sessionId;
  busy=true;
  historyBox.querySelector(".welcome")?.remove();
  const turn=el("article",""), status=el("p","","progress"), log=fold("执行记录");
  status.setAttribute("role","status");
  status.textContent="正在提交…";
  const list=el("ol","");
  log.open=true; log.append(list);
  turn.append(el("strong",question),status,log);
  historyBox.append(turn); historyBox.scrollTop=turn.offsetTop;
  $("question").value="";
  lockControls();
  let job;
  try {
    const sample=question.match(/第\s*(\d+)\s*(?:个|条|行)/);
    job=await jsonPost("ask",{session_id:sid,config,question,background:true,
      target:$("target").value||null,parameters:params,sample_position:sample?Number(sample[1]):position});
    while(sid===sessionId) {
      showEvents(list,job);
      const plan=job.events.find(e=>e.type==="plan");
      if(plan && !turn.dataset.planned) {
        acceptPlan(plan,turn); turn.dataset.planned="yes"; lockControls();
      }
      if(job.status==="error") throw Object.assign(Error(job.message),{code:job.code});
      if(job.status==="done") {
        status.textContent="已完成 · "+seconds(job.elapsed_ms)+" · 复用 "+job.events.filter(e=>e.type==="reused").length+" 步";
        log.open=false;
        resultsView(turn,job);
        return;
      }
      const last=job.events.at(-1);
      status.textContent=(job.status==="queued"?"排队中":last?.tool?tasks[last.tool][0]:"规划中")+" · "+seconds(job.elapsed_ms);
      await new Promise(resolve=>setTimeout(resolve,950));
      if(sid!==sessionId) return;
      try { job=await jsonPost("progress",{session_id:sid,job_id:job.job_id}); }
      catch(err) {
        if(err.code) throw err;
        status.textContent="连接中断，正在重新查询进度…";
        await new Promise(resolve=>setTimeout(resolve,2000));
      }
    }
  } catch(err) {
    if(sid!==sessionId) return;
    status.className="empty";
    status.textContent=err.message;
    turn.append(err.code===404?action("重新加载当前表",()=>load(current,selected,sample)):
      action("编辑后重试",()=>draft(question)));
  } finally {
    if(sid===sessionId) {busy=false; lockControls();}
  }
}
$("ask").onsubmit=e=>{
  e.preventDefault();
  const q=$("question").value.trim();
  if(!q||busy||loading) return;
  const config={base_url:$("base").value.trim(),model:$("model").value.trim(),api_key:$("key").value.trim()};
  if(!Object.values(config).every(Boolean)) return $("settings").showModal();
  analyze(q,config);
};
$("question").onkeydown=e=>{
  if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing) { e.preventDefault(); $("ask").requestSubmit(); }
};
$("synthetic").click();
