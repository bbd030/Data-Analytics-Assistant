// Insert data after lexing so even Markdown
// punctuation, line breaks and HTML in feature names stay literal text.
function conclusion(job) {
  const box=el("div","","answer");
  const values=[];
  function slot(value) {
    values.push(String(value));
    return "{{"+(values.length-1)+"}}";
  }
  const lines=["### 分析结论",""];
  for(const sentence of job.answer.split("\n")) lines.push("- "+slot(sentence));
  const {report,roc,split}=job.results;
  if(split) {
    lines.push("","| 指标 | 结果 |","| --- | --- |",
      "| 测试集记录 | "+slot(split.test_rows)+" |");
    if(report) lines.push("| 准确率 | **"+slot(percent(report.report.accuracy))+"** |");
    if(roc) lines.push("| 宏平均 AUC | **"+slot(roc.auc.macro.toFixed(4))+"** |");
    if(split.overlap_rows) lines.push("","> 测试集与训练集有重复记录，评估结果可能偏高。");
  } else if(job.results.inspect) lines.push("","记录数　**"+slot(job.results.inspect.rows)+"**");
  const dynamic=job.results.python;
  function inline(parent,tokens) {
    for(const token of tokens) {
      if(token.type==="text" && token.tokens) {
        inline(parent,token.tokens);
      } else if(token.type==="strong") {
        const bold=el("strong","");
        inline(bold,token.tokens);
        parent.append(bold);
      } else {
        parent.append(dynamic ? token.raw.replace(/\{\{(rows|cols|first)\}\}/g,(_,k)=>dynamic.slots[k]??"无")
          : token.raw.replace(/\{\{(\d+)\}\}/g,(_,i)=>values[i]));
      }
    }
  }
  for(const token of marked.lexer(dynamic?.template??lines.join("\n"))) {
    if(token.type==="space") continue;
    if(token.type==="list") {
      const list=el("ul","");
      for(const item of token.items) {
        const li=el("li","");
        inline(li,item.tokens);
        list.append(li);
      }
      box.append(list);
    } else if(token.type==="table") {
      const wrap=el("div","","scroll"), t=el("table","");
      for(const cells of [token.header,...token.rows]) {
        const row=t.insertRow();
        for(const cell of cells) {
          const node=el(cell.header?"th":"td","");
          inline(node,cell.tokens);
          row.append(node);
        }
      }
      wrap.append(t);
      box.append(wrap);
    } else {
      const node=el(token.type==="heading"?"h3":token.type==="blockquote"?"blockquote":"p","");
      inline(node,token.tokens??[token]);
      box.append(node);
    }
  }
  return box;
}
