const tasks = {
  inspect:["数据检查","检查数据概况、类别分布、缺失和重复。"],
  split:["分层划分","对标签编码，按标签分层划分训练集和测试集。"],
  rfecv:["特征筛选","在训练集用随机森林做 RFECV，绘制交叉验证准确率折线图。"],
  train:["模型训练","用入选特征训练 XGBoost，网格搜索并输出最优参数。"],
  report:["分类报告","输出测试集分类报告、准确率和召回率最低的类别。"],
  confusion:["混淆矩阵","绘制混淆矩阵，分析最多的误判方向。"],
  roc:["ROC 曲线","绘制各类别和宏平均 ROC 曲线，输出 AUC。"],
  shap:["SHAP 解释","绘制全表 SHAP 特征贡献图和各类别样本瀑布图。"],
  all:["完整流程","执行完整流程"]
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
  const value=profile.stats[0]?.["字段"];
  const group=target || profile.fields.find(f=>f.name!==value)?.name;
  if(value) {
    $("suggestions").append(action("均值",()=>draft("计算 "+value+" 的平均值")),
      action("分布图",()=>draft("画 "+value+" 的直方图并统计分布")));
    if(group && group!==value) $("suggestions").append(action("分组求和",()=>draft("按 "+group+" 分组求和 "+value)));
  }
  if (!ready) $("suggestions").append(el("small",target?"训练需无缺失、数值特征和离散标签。":"选择目标列后可查看分类任务。"));
  for (const [id,[name,q]] of Object.entries(tasks)) {
    if (ready || id==="inspect") $("suggestions").append(action(name,()=>draft(
      id==="shap"?q.replace("样本","第 "+position+" 条样本"):q)));
  }
}
function resetAnalysis(d, autoTarget) {
  explicitParams=false;
  activeStream?.abort();
  expireCharts();
  profile=d; busy=false; params=defaults; position=2; lastPlan=null;
  $("target").replaceChildren(new Option("无需分类目标",""),...d.fields.map(f=>new Option(f.name,f.name)));
  if (autoTarget) $("target").value="label";
  $("question").value="";
  const welcome=el("div","","welcome");
  welcome.append(el("h3","从表格提问开始"),el("p","写出完整列名，文本筛选值加引号。统计和绘图可直接提问，分类训练需选择目标列。通用分析只向模型发送任务词、代号、类型和结果结构，数值在本机填入。"),
    el("p","首次提问请先配置模型。请求评价或解释时会自动补齐训练步骤。"));
  historyBox.replaceChildren(welcome);
  refresh();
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
  explicitParams=true;
  params={seed:+$("seed").value,test_size:+$("test_size").value,folds:+$("folds").value,grid:gridValues()};
  position=+$("position").value;
  refresh(); $("options").close();
};
const seconds=ms=>ms<1000?ms+" 毫秒":(ms/1000).toFixed(1)+" 秒";
const stages={understanding:"理解需求",planning:"选择工具",generating:"生成代码",computing:"执行计算",retry:"自动纠错",attempt:"执行结果",concluding:"生成结论"};
function showEvents(box,job) {
  const events=job.events;
  for(const e of events.slice(box.childElementCount)) {
    const label=stages[e.type]??({plan:"计划已确认",started:"开始",completed:"完成",reused:"复用已有结果",failed:"失败"}[e.type]??e.type);
    const title=label+(e.tool?" · "+tasks[e.tool][0]:"");
    const line=el("li","",e.type);
    const duration=e.duration_ms==null?"":" · 耗时 "+seconds(e.duration_ms);
    const text=seconds(e.elapsed_ms)+"　"+title+duration;
    if(e.attempt) {
      line.textContent=text+" · "+(e.type==="retry"?"第 "+(e.attempt-1)+" 次纠错":"第 "+e.attempt+" 次执行");
      if(e.error) line.append(el("strong"," · "+e.error));
      else if(e.type==="attempt") line.append(" · 成功");
      if(e.source!=null || e.stdout!=null) {
        const detail=fold(e.source!=null?"Python 代码":"标准输出");
        detail.append(el("pre",e.source??(e.stdout||"无输出")));
        line.append(detail);
      }
    } else if(e.aliases) {
      line.textContent=text+" · "+Object.entries(e.aliases).map(([a,b])=>a+" = "+b).join("，");
    } else if(e.tool && e.parameters) {
      const detail=fold(text);
      const names={target:"目标列",seed:"种子",test_size:"测试比例",folds:"折数",grid:"网格",features:"训练特征",inputs:"依赖",sample_position:"样本位置"};
      for(const [key,value] of Object.entries(e.parameters)) {
        const v=key==="inputs"?value.map(k=>tasks[k][0]).join("、"):typeof value==="object"&&value?JSON.stringify(value):value;
        detail.append(el("div",names[key]+"　"+(v==="" || v==null?"无":v)));
      }
      line.append(detail);
    } else line.textContent=text;
    box.append(line);
  }
}
let activeStream;
async function* snapshots(body,signal) {
  const response=await fetch("/api/ask",{method:"POST",signal,body:JSON.stringify(body),
    headers:{"Content-Type":"application/json",Accept:"text/event-stream"}});
  if(!response.ok) {
    const error=await response.json();
    throw Object.assign(Error(error.detail),{code:response.status});
  }
  if(!response.headers.get("content-type")?.startsWith("text/event-stream")) throw Error("流格式错误");
  const reader=response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer="";
  try {
    while(true) {
      let timer;
      const next=await Promise.race([reader.read(),new Promise((_,reject)=>{
        timer=setTimeout(()=>reject(Error("连接超时")),30000);
      })]).finally(()=>clearTimeout(timer));
      if(next.done) throw Error("连接中断");
      buffer+=next.value;
      const frames=buffer.split(/\r?\n\r?\n/);
      buffer=frames.pop();
      for(const frame of frames) {
        const data=frame.split(/\r?\n/).filter(l=>l.startsWith("data:")).map(l=>l.slice(5)).join("\n");
        if(data) yield JSON.parse(data);
      }
    }
  } finally { reader.cancel().catch(()=>{}); }
}
async function* follow(body,status,signal) {
  const ticket={session_id:body.session_id,job_id:body.stream_id};
  for(let attempt=0;!signal.aborted;attempt++) {
    try {
      for await(const job of snapshots(attempt?ticket:body,signal)) {
        if(job.job_id!==ticket.job_id) throw Error("任务编号不一致");
        yield job;
        if(["done","error"].includes(job.status)) return;
      }
    } catch(err) {
      if(signal.aborted) return;
      if(err.code>=400) throw err;
      if(attempt>=3) throw Error("连接中断，无法确认执行结果。请检查本机服务后再试。");
      status.textContent="连接中断，正在恢复原任务…";
      await new Promise(resolve=>setTimeout(resolve,500*2**attempt));
    }
  }
}
function fold(label) {
  const d=el("details","");
  d.append(el("summary",label));
  return d;
}
function acceptPlan(plan,turn) {
  const p=plan.parameters;
  params=p;
  const explainsSample=plan.tools.includes("shap");
  if(explainsSample) position=plan.sample_position;
  if(plan.target) {
    $("target").value=plan.target;
    $("target").options[0].disabled=true;
  }
  if(lastPlan && (lastPlan.target!==plan.target || JSON.stringify(lastPlan.parameters)!==JSON.stringify(p))) {
    expireCharts();
  } else if(lastPlan && lastPlan.sample_position!==plan.sample_position) expireCharts("shap");
  lastPlan=plan;
  refresh();
  const info=fold("生效参数与工具计划");
  const sampleInfo=explainsSample?" · 样本 "+position:"";
  info.append(el("p","目标列 "+(plan.target??"未选择")+" · "+summary(p)+sampleInfo),
    el("p",plan.tools.map(k=>tasks[k][0]).join(" → ")),
    el("p","树数 "+p.grid.n_estimators+"　深度 "+p.grid.max_depth+"　学习率 "+p.grid.learning_rate));
  turn.append(info);
}
let explicitParams=false;
async function analyze(question,config,workflow="") {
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
  activeStream=new AbortController();
  try {
    const sample=question.match(/第\s*(\d+)\s*(?:个|条|行)/);
    const body={session_id:sid,config,question,stream_id:crypto.randomUUID(),
      target:$("target").value||null,parameters:explicitParams?params:{grid:params.grid},
      ...memoryOptions(),workflow,sample_position:sample?Number(sample[1]):position};
    for await(const job of follow(body,status,activeStream.signal)) {
      if(sid!==sessionId) return;
      showEvents(list,job);
      historyBox.scrollTop=turn.offsetTop;
      const plan=job.events.find(e=>e.type==="plan");
      if(plan && !turn.dataset.planned) {
        acceptPlan(plan,turn); turn.dataset.planned="yes"; lockControls();
      }
      if(job.status==="error") throw Object.assign(Error(job.message),{code:job.code});
      if(job.status==="done") {
        status.textContent="已完成 · "+seconds(job.elapsed_ms)+" · 复用 "+job.events.filter(e=>e.type==="reused").length+" 步";
        log.open=!!job.results.python;
        if(job.recall) showRecall(turn,job.recall);
        resultsView(turn,job);
        historyBox.scrollTop=turn.offsetTop;
        return;
      }
      const last=job.events.at(-1);
      const stage=stages[job.events.findLast(e=>stages[e.type])?.type]??"排队中";
      status.textContent=(last?.tool?tasks[last.tool][0]:stage)+" · "+seconds(job.elapsed_ms);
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
  if(handleMemory(q)) return;
  const config={base_url:$("base").value.trim(),model:$("model").value.trim(),api_key:$("key").value.trim()};
  if(!Object.values(config).every(Boolean)) return $("settings").showModal();
  analyze(q,config);
};
$("question").onkeydown=e=>{
  if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing) { e.preventDefault(); $("ask").requestSubmit(); }
};
// resetAnalysis needs the chart handlers defined by the later deferred script.
document.addEventListener("DOMContentLoaded",()=> $("synthetic").click(),{once:true});
