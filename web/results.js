const percent = n => (100*n).toFixed(2)+"%";
function resultTable(parent,titles,rows) {
  const box=el("div","","scroll");
  table(box,titles,rows);
  parent.append(box);
}
function showResult(box,tool,r,classes) {
  const grid=(titles,rows)=>resultTable(box,titles,rows);
  const note=text=>box.append(el("p",text));
  const label=i=>i+" · "+classes[i];
  switch(tool) {
    case "inspect":
      if(r.class_counts) {
        note("重复记录 "+r.duplicate_rows+" 条，同特征异标签 "+r.conflicting_feature_groups+" 组，无穷值 "+r.infinite_values+" 个。");
        note("非数值特征　"+(r.non_numeric_features.join("、")||"无"));
        grid(["原始标签","记录数（不含缺失标签）"],Object.entries(r.class_counts));
      }
      grid(["字段","缺失数"],Object.entries(r.missing));
      break;
    case "split":
      grid(["训练集","测试集","测试集与训练集重复"],[[r.train_rows,r.test_rows,r.overlap_rows]]);
      if(r.overlap_rows) note("重复记录可能使成绩偏高，不能据此判断独立个体上的表现。");
      grid(["编码","原始标签"],classes.map((c,i)=>[i,c]));
      break;
    case "rfecv":
      note("保留 "+r.selected.length+" 项　"+r.selected.join("、"));
      if(r.cv_accuracy.length) grid(["特征数","训练集交叉验证平均准确率"],r.cv_accuracy.map((v,i)=>[i+1,percent(v)]));
      else note("仅一个特征，直接保留，未运行筛选。");
      break;
    case "train":
      note(r.objective+" · "+r.folds+" 折 · "+r.candidates+" 组参数");
      grid(["树数","最大深度","学习率","最佳平均负对数损失"],[[r.best_params.n_estimators,
        r.best_params.max_depth,r.best_params.learning_rate,r.best_neg_log_loss.toFixed(6)]]);
      note("训练特征　"+r.features.join("、"));
      break;
    case "report": {
      note("留出测试集准确率　"+percent(r.report.accuracy));
      const row=(name,v)=>[name,percent(v.precision),percent(v.recall),percent(v["f1-score"]),v.support];
      grid(["编码 · 原标签","精确率","召回率","F1","样本数"],[
        ...classes.map((_,i)=>row(label(i),r.report[i])),
        row("宏平均",r.report["macro avg"]),row("加权平均",r.report["weighted avg"])]);
      break;
    }
    case "confusion": {
      grid(["真实 ↓ / 预测 →",...classes.map((_,i)=>label(i)),"合计"],
        r.matrix.map((row,i)=>[label(i),...row,row.reduce((a,b)=>a+b,0)]));
      const errors=r.matrix.flatMap((row,i)=>row.map((n,j)=>({i,j,n})).filter(x=>x.i!==x.j && x.n));
      const max=errors.reduce((a,x)=>Math.max(a,x.n),0);
      if(max) note("最多误判（各 "+max+" 条）　"+errors.filter(x=>x.n===max).map(x=>label(x.i)+" → "+label(x.j)).join("、"));
      break;
    }
    case "roc":
      grid(["一对其余","测试集 AUC"],Object.entries(r.auc).map(([k,v])=>[k==="macro"?"宏平均（插值）":label(k),v.toFixed(4)]));
      break;
    case "shap": {
      note("全表平均绝对 SHAP 值。原表第 "+r.sample_position+" 条的瀑布图解释原始分数，不能直接当作概率。");
      const scores=Object.values(r.mean_abs_shap);
      const rows=Object.keys(scores[0]).map(f=>{
        const vals=scores.map(s=>s[f]);
        return [f,...vals,vals.reduce((a,b)=>a+b,0)];
      }).sort((a,b)=>b.at(-1)-a.at(-1));
      grid(["特征",...classes.map((_,i)=>label(i)),"合计"],rows.map(([f,...vals])=>[f,...vals.map(n=>n.toFixed(6))]));
      break;
    }
  }
}
function expireCharts(only) {
  for(const figure of historyBox.querySelectorAll("figure")) {
    if(only && figure.dataset.tool!==only) continue;
    const img=figure.querySelector("img");
    if(img?.src) URL.revokeObjectURL(img.src);
    figure.replaceWith(el("p","此图已随实验条件变化失效。"));
  }
}
function chart(parent,tool,name,files,classes) {
  const title={analysis:"自定义分析图",rfecv:"特征筛选",roc:"ROC 曲线",confusion:"混淆矩阵",contributions:"全表特征贡献"}[name]
    ||"瀑布图 · 类别 "+classes[Number(name.split("_")[1])];
  const sid=sessionId, figure=el("figure",""), msg=el("p",""), image=el("img","");
  figure.dataset.tool=tool;
  image.alt=title; image.hidden=true;
  const bar=el("div","","actions");
  async function fetchFile(ext,preview=false) {
    const file=files.find(f=>f.name===name+"."+ext);
    msg.textContent="正在读取…";
    try {
      const res=await fetch("/api/artifact",{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({session_id:sid,artifact_id:file.artifact_id})});
      if(!res.ok) throw Error((await res.json()).detail);
      const blob=await res.blob();
      if(!figure.isConnected || sid!==sessionId) return;
      const url=URL.createObjectURL(blob);
      if(preview) {
        if(image.src) URL.revokeObjectURL(image.src);
        image.src=url; image.hidden=false;
      } else {
        const a=el("a","");
        a.href=url; a.download=file.name; a.click();
        setTimeout(()=>URL.revokeObjectURL(url),30000);
      }
      msg.textContent="";
    } catch(err) {msg.textContent=err.message+" 请稍后重试或重新分析。";}
  }
  bar.append(action("预览",()=>fetchFile("png",true)),action("PNG",()=>fetchFile("png")),action("PDF",()=>fetchFile("pdf")));
  figure.append(el("figcaption",title),bar,msg,image);
  parent.append(figure);
  // Defer plotting until the result section is opened.
  parent.addEventListener("toggle",()=>{
    if(parent.open && figure.isConnected && !image.src && !busy) fetchFile("png",true);
  });
}
function resultsView(turn,job) {
  const r=job.results.python;
  if(r) {
    const summary=fold("分析结论"), grid=fold("结果表 · "+r.shape.join(" × "));
    summary.append(conclusion(job));
    resultTable(grid,r.table.columns,r.table.data);
    if(r.shape[0]>50 || r.shape[1]>15) grid.append(el("small","仅展示前 50 行、15 列。"));
    turn.append(summary,grid);
    summary.open=grid.open=true;
    if(r.artifacts.length) {
      const plots=fold("图表与下载");
      turn.append(plots);
      chart(plots,"python","analysis",r.artifacts,[]);
      plots.open=true;
    }
    return;
  }
  turn.append(conclusion(job));
  const classes=job.results.split?.classes;
  for(const [tool,r] of Object.entries(job.results)) {
    const reused=job.events.some(e=>e.type==="reused" && e.tool===tool);
    const section=fold(tasks[tool][0]+(reused?" · 已复用":""));
    section.dataset.tool=tool;
    showResult(section,tool,r,classes);
    for(const file of r.artifacts??[]) {
      if(file.name.endsWith(".png")) chart(section,tool,file.name.slice(0,-4),r.artifacts,classes);
    }
    turn.append(section);
    section.open=lastPlan.tools.length===1 && lastPlan.tools.includes(tool);
  }
}
