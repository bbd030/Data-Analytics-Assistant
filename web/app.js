const $ = id => document.getElementById(id);
function el(tag, text, cls) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
async function post(url, body, headers = {}) {
  const response = await fetch(url, {method:"POST", body, headers});
  const obj = await response.json();
  if (!response.ok) throw Object.assign(Error(obj.detail?.message || obj.detail || "服务返回错误。"), {code:response.status});
  return obj;
}
function table(target, titles, rows) {
  const box = typeof target === "string" ? $(target) : target;
  if (!rows.length) {
    box.replaceChildren(el("p", target === "stats" ? "没有可统计的数值列。" : "暂无数据。", "empty"));
    return;
  }
  const t = el("table", "");
  const head = t.createTHead().insertRow();
  titles.forEach(title => head.append(el("th", title)));
  const body = t.createTBody();
  for (const values of rows) {
    const row = body.insertRow();
    for (const value of values) {
      const cell = row.insertCell();
      if (value == null) cell.append(el("span", target === "preview" ? "缺失" : "—", "missing"));
      else cell.textContent = value;
    }
  }
  box.replaceChildren(t);
}
function formatStatistic(value) {
  if (typeof value !== "number") return value;
  if (value !== 0 && Math.abs(value) < 0.0001) return value.toExponential(4);
  return +value.toFixed(4);
}
function render(d) {
  $("sheet").replaceChildren(...d.sheets.map(s => new Option(s, s, false, s === d.sheet)));
  const missing = d.fields.reduce((total, field) => total + field.missing, 0);
  const metrics = [["记录数",d.rows],["字段数",d.cols],["数值字段",d.stats.length],["缺失单元格",missing]];
  $("metrics").replaceChildren(...metrics.map(([title,n]) => {
    const box = el("div",title,"metric");
    box.append(el("b", n.toLocaleString()));
    return box;
  }));
  $("limit").textContent = "前 " + d.preview.length + " 行 / 共 " + d.rows + " 行";
  const names = d.fields.map(f => f.name);
  table("preview", ["序号", ...names], d.preview.map((r,i) => [i+1,...names.map(k => r[k])]));
  table("fields", ["列名","数据类型","缺失数"], d.fields.map(f => [f.name,f.type,f.missing]));
  const keys = ["字段","count","mean","std","min","25%","50%","75%","max"];
  table("stats", ["字段","有效数","均值","标准差","最小值","25%","中位数","75%","最大值"],
    d.stats.map(r => keys.map(k => formatStatistic(r[k]))));
  $("notice").textContent = d.warning;
  $("data").hidden = false;
}
let current, selected, sample, sessionId;
async function load(file, sheet, demo = false) {
  const controls = ["demo","synthetic","choose","sheet"].map($);
  controls.forEach(b => b.disabled = true);
  loading = true; lockControls();
  $("notice").textContent = "正在本机读取表格…";
  try {
    if (!file && demo) {
      const response = await fetch("/example.xlsx");
      if (!response.ok) throw Error("示例文件加载失败。");
      file = new File([await response.blob()], "门诊统计.xlsx");
    }
    const body = new FormData();
    body.append("file",file);
    if (sessionId) body.append("session_id",sessionId);
    if (sheet) body.append("sheet",sheet);
    const d = await post(sheet ? "/api/sheet" : "/api/upload",body);
    sessionId = d.session_id;
    render(d);
    resetAnalysis(d, demo && file.name === "合成三分类.csv");
    current = file; selected = d.sheet; sample = demo;
    $("name").textContent = file.name;
    $("badge").hidden = !demo;
  } catch (err) {
    if (current) $("sheet").value = selected;
    $("notice").textContent = err.message + (current ? " 下方仍显示上一次成功读取的数据。" : "");
  } finally {
    controls.forEach(b => b.disabled = false);
    loading = false; lockControls();
  }
}
$("choose").onclick = () => $("file").click();
$("file").onchange = e => {
  if (e.target.files.length) load(e.target.files[0]);
  e.target.value = "";
};
$("sheet").onchange = () => load(current,$("sheet").value,sample);
$("demo").onclick = () => load(null,null,true);
for (const tab of ["desc","types"]) {
  $(tab).onclick = () => {
    $("desc").setAttribute("aria-pressed",tab === "desc");
    $("types").setAttribute("aria-pressed",tab === "types");
    $("stats").hidden = tab !== "desc";
    $("fields").hidden = tab !== "types";
  };
}
const storageKey = "yibiao.model";
function mask() { $("key").type = "password"; $("show").textContent = "显示"; }
function resetStatus() {
  $("result").textContent = "";
  $("dot").className = $("result").className = "";
  $("status").textContent = "模型配置";
}
try {
  const cfg = JSON.parse(localStorage.getItem(storageKey) || "{}");
  $("base").value = cfg.base_url || "";
  $("model").value = cfg.model || "";
  $("key").value = cfg.api_key || "";
  $("remember").checked = !!cfg.api_key;
} catch { $("result").textContent = "浏览器存储不可用。"; }
$("config").onclick = () => $("settings").showModal();
$("close").onclick = () => $("settings").close();
$("settings").onclose = mask;
$("show").onclick = () => {
  if ($("key").type === "text") mask();
  else { $("key").type = "text"; $("show").textContent = "隐藏"; }
};
$("clear").onclick = () => {
  $("form").reset(); mask(); resetStatus();
  try { localStorage.removeItem(storageKey); $("result").textContent = "配置已清除。"; }
  catch { $("result").textContent = "请在浏览器中清除此网站的存储。"; }
};
function forgetStoredKey() {
  try {
    const stored = JSON.parse(localStorage.getItem(storageKey) || "{}");
    if (!stored?.api_key) return;
    // Forget the secret first, even if saving the non-secret preferences fails.
    localStorage.removeItem(storageKey);
    localStorage.setItem(storageKey,JSON.stringify({base_url:stored.base_url,model:stored.model}));
  } catch {
    try { localStorage.removeItem(storageKey); }
    catch { $("result").textContent = "无法移除已存密钥，请在浏览器中清除此网站的存储。"; }
  }
}
$("form").oninput = e => {
  if (e.target === $("remember")) {
    if (!e.target.checked) forgetStoredKey();
    return;
  }
  resetStatus();
  if (e.target !== $("base")) return;
  // Never forward a previously saved key to a newly typed service.
  $("key").value = "";
  if ($("remember").checked) forgetStoredKey();
  $("remember").checked = false;
  mask();
};
$("form").onsubmit = async e => {
  e.preventDefault(); resetStatus(); mask();
  const cfg = {base_url:$("base").value.trim(),model:$("model").value.trim(),api_key:$("key").value.trim()};
  let warning = "";
  const controls = [...$("form").elements].filter(c => c.id !== "close");
  controls.forEach(c => c.disabled = true);
  $("result").textContent = "正在测试…";
  try {
    const out = await post("/api/test",JSON.stringify(cfg),{"Content-Type":"application/json"});
    try {
      const stored = {base_url:cfg.base_url,model:cfg.model};
      if ($("remember").checked) stored.api_key = cfg.api_key;
      localStorage.setItem(storageKey,JSON.stringify(stored));
    } catch { warning = " 浏览器未能保存配置。"; }
    $("result").textContent = "连接成功。模型回复：“" + out.reply + "”" + warning;
    $("dot").className = $("result").className = "ok";
    $("status").textContent = "模型已连接";
  } catch (err) { $("result").textContent = err.message + warning; }
  finally { controls.forEach(c => c.disabled = false); }
};
$("synthetic").onclick = () => {
  const rows = Array.from({length:60}, (_,i) => [i%3,i,"cab"[i%3]].join(","));
  load(new File([["signal,noise,label",...rows].join("\n")], "合成三分类.csv"), null, true);
};
