const memPanel=$("memPanel");
let memId=crypto.randomUUID(), memEnabled=true;
try {
  memId=localStorage.getItem("analysis.memory.id")||memId;
  localStorage.setItem("analysis.memory.id",memId);
  memEnabled=localStorage.getItem("analysis.memory.enabled")!=="0";
} catch { memEnabled=false; }
$("memOn").checked=memEnabled;
function memoryOptions(){
  return {profile_id:memEnabled?memId:null,use_memory:memEnabled};
}
async function memoryCall(op,extra={}){
  return post("/api/memory",JSON.stringify({profile:memId,session_id:sessionId||"",action:op,...extra}),
    {"Content-Type":"application/json"});
}
function memRow(text,...buttons){
  const row=el("div","","memRow");
  row.append(el("span",text),...buttons);
  return row;
}
function runSaved(text,key=""){
  if(!memEnabled||busy||loading||!sessionId) return;
  if(key&&!$("target").value){
    $("memNotice").textContent="请先关闭面板，在当前表选择目标列。"; return;
  }
  const cfg={base_url:$("base").value.trim(),model:$("model").value.trim(),api_key:$("key").value.trim()};
  memPanel.close();
  if(!Object.values(cfg).every(Boolean)) return $("settings").showModal();
  analyze(text,cfg,key);
}
async function renderMemory(op="list",extra={}){
  const note=$("memNotice");
  note.textContent=op==="search"?"正在本机检索…":"";
  try{
    const data=await memoryCall(op,extra);
    const box=$("memItems"), turns=$("memTurns");
    box.replaceChildren(); turns.replaceChildren();
    note.textContent=data.source||(!memEnabled?"记忆已暂停。已保存的内容仍可管理。":"");
    if(data.pending){
      const stepNames=data.pending.slice(5).split(",").map(k=>tasks[k][0]).join(" → ");
      box.append(memRow("待确认 · "+stepNames,action("记住",()=>renderMemory("confirm",{key:data.pending})),
        action("忽略",()=>renderMemory("dismiss"))));
    }
    const items=op==="search"?[...data.hits,...data.items.filter(i=>!i.key.startsWith("flow:")&&(i.label+i.value).includes(extra.query))]:data.items;
    for(const i of items){
      const flow=i.key.startsWith("flow:");
      const edit=flow?action("复用",()=>runSaved("复用流程 · "+i.label,i.key)):action("编辑",()=>{
        $("memKey").value=i.key; $("memKey").onchange(); $("memValue").value=i.value; $("memValue").focus();
      });
      edit.disabled=flow&&!memEnabled;
      const row=memRow((flow?"已确认流程 · ":"偏好 · ")+i.label+" "+i.value+
        (i.score!=null?" · 相似度 "+i.score:""),edit,action("删除",()=>renderMemory("delete",{key:i.key})));
      row.title=i.updated; box.append(row);
    }
    if(!items.length)box.append(el("p",op==="search"?"没有匹配的记忆":"尚无已保存的记忆"));
    const summary=Object.entries(data.summary).map(([k,n])=>k+" "+n+" 次").join("，");
    if(summary)turns.append(el("p","早期摘要 · "+summary));
    for(const text of data.milestones) turns.append(el("p","最近完成 · "+text));
    for(const t of data.turns)turns.append(memRow("第 "+t.number+" 轮 · "+t.label,
      action("重做",()=>runSaved("回到第"+t.number+"轮"))));
    if(!data.turns.length)turns.append(el("p","暂无已完成的分析"));
  }catch(e){note.textContent=e.message}
}
function openMemory(query=""){
  if(!memPanel.open)memPanel.showModal();
  $("memQuery").value=query;
  if(query)renderMemory("search",{query});else renderMemory();
}
function handleMemory(q){
  if(!memEnabled)return false;
  if(/^(请)?(记住|以后|默认)/.test(q)){
    openMemoryForSave(q);return true;
  }
  if(/^(查询记忆|搜索记忆|之前做过什么|按上次|按照上次|复用上次)/.test(q)){
    openMemory(q.startsWith("之前")?"":q.slice(0,240));return true;
  }
  return false;
}
async function openMemoryForSave(q){
  memPanel.showModal();
  await renderMemory("remember",{query:q});
  if(!$("memNotice").textContent)$("question").value="";
}
function showRecall(turn,r){
  const detail=fold("本次使用的记忆 · "+r.used.length);
  for(const s of r.used)detail.append(el("p",s));
  if(!r.used.length)detail.append(el("p","本轮未引用历史任务或偏好。"));
  if(r.pending)detail.append(action("查看待确认流程",()=>openMemory()));
  turn.append(detail);
}
$("memoryOpen").onclick=()=>openMemory();
$("memClose").onclick=()=>memPanel.close();
$("memAll").onclick=()=>openMemory();
$("memOn").onchange=async()=>{
  try{
    if(!$("memOn").checked)await memoryCall("forget");
    memEnabled=$("memOn").checked;
    localStorage.setItem("analysis.memory.enabled",memEnabled?"1":"0");
    await renderMemory();
  }catch(e){$("memOn").checked=memEnabled;$("memNotice").textContent=e.message}
};
$("memKey").onchange=()=>{
  $("memValue").value="";
  $("memValue").placeholder=({color:"红色、蓝色或绿色",seed:"非负整数",folds:"2 至 10",test_size:"0.1 至 0.5"})[$("memKey").value];
};
$("memEdit").onsubmit=e=>{
  e.preventDefault();renderMemory("save",{key:$("memKey").value,value:$("memValue").value.trim()});
};
$("memSearch").onsubmit=e=>{e.preventDefault();openMemory($("memQuery").value.trim())};
$("memClear").onclick=()=>{if(confirm("清空已保存的偏好、流程和本表短期记忆？"))renderMemory("clear")};
