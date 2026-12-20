"use strict";
const $ = s => document.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, a => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[a]);
const fmt = f => esc(f || "—").replace(/(\d+)/g,"<sub>$1</sub>");
const pct = v => v == null ? "—" : (v*100).toFixed(1)+"%";
const opt = (entries, active) => entries.map(e => {
  const [key, name] = Array.isArray(e) ? e : [e, e];
  return `<option value="${esc(key)}" ${key===active?"selected":""}>${esc(name)}</option>`;
}).join("");
const input = (label, key, value="", extra="") => `<div><label for="${key}">${label}</label><input id="${key}" name="${key}" value="${esc(value)}" ${extra}></div>`;
const select = (label,key,entries,value) => `<div><label for="${key}">${label}</label><select id="${key}" name="${key}">${opt(entries,value)}</select></div>`;
const pair = (a,b) => `<div class="pair">${a}${b}</div>`;
const svg = {
  run:'<path d="M4 12h15m-6-6 6 6-6 6"/>',
  export:'<path d="M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4"/>',
  print:'<path d="M6 8V3h12v5m0 9h3V8H3v9h3m0-3h12v7H6zm11-3h1"/>'
};
const icon = k => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true">${svg[k]}</svg>`;
const routes = {"hrms-msms":"HRMS/MS · 高分辨串联谱","hrms-ms1":"HRMS · 准确质量","lc-mrm":"LC-MRM · 液相离子对","gc-mrm":"GC-MRM · 气相离子对","lc-ms1":"LC-MS1 · 单级离子","gc-ei":"GC-EI · 特征离子","library":"文献方法库"};
const toolNames = {infer_molecular_formulas:"分子式推断",search_pubchemlite_candidates:"质量检索",run_metfrag_scoring:"碎裂评分",search_spectral_analogs:"类似谱检索",get_exposure_knowledge:"环境注释",lookup_pollutant_methods:"文献方法"};
let cfg, route, result, lastInput, selected=0, tab="candidates", busy=false, version=0;
const token = $('meta[name="session"]')?.content;
const archive = $("#cases") ? JSON.parse($("#cases").textContent) : null;
const msg = text => { $("#notice").textContent=text; $("#notice").hidden=!text; };
const error = text => { $("#error").textContent=text; $("#error").hidden=!text; };
const isHR = () => route.startsWith("hrms");
const msms = () => route==="hrms-msms";
const lib = () => route==="library";
const isMethod = () => !isHR() && !lib();
function fields(r) {
  route=r;
  const spec=cfg.examples[r];
  const group=isHR()?"hrms-msms":lib()?"library":"lc-mrm";
  document.querySelectorAll("nav button").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.mode===group)));
  let html=lib()?"":select("采集模式","route",Object.entries(routes).filter(([k])=>isHR()?k.startsWith("hrms"):!k.startsWith("hrms")&&k!=="library"),r);
  if (isHR()) {
    html+=pair(input("母离子 m/z","mz",spec.mz,'type="number" step="any" min="0.000001" required'),select("加合物","adduct",cfg.adducts,spec.adduct));
    if(msms()) html+=pair(input("仪器类型","instrument",spec.instrument,'maxlength="100"'),input("碰撞能","energy",spec.energy,'maxlength="100"'));
    else html+='<p class="hint">按中性质量 ±5 ppm 查询，仅列出质量相容候选。请勿输入整数监测通道。</p>';
  } else if (lib()){
    html+=input("化合物名称或标识","query",spec.query,'required maxlength="160" minlength="2"');
    html+='<p class="hint">支持英文名称、缩写、CAS、分子式与 InChIKey。</p>';
    html+=select("平台","platform",[["all","LC 与 GC"],"LC","GC"],"all");
  } else {
    if(r.startsWith("lc")){
      html+=pair(select("离子源","source",["ESI","HESI","APCI","APPI"],"ESI"),select("极性","polarity",[["negative","负离子"],["positive","正离子"]],"negative"));
      html+=select("加合物（可选）","adduct",[["","全部加合物"],...cfg.adducts],"");
    } else html+=select("离子源","source",r==="gc-ei"?["EI"]:["EI","NCI","ECNI"],"EI");
    html+=input("通道容差 / Da","tolerance","0",'type="number" min="0" max="0.5" step="any" required');
  }
  if(spec.text){
    const paired=r.endsWith("mrm");
    const title=msms()?"碎片峰表":paired?"监测离子对":"特征离子 m/z";
    const hint=msms()?"每行两列，依次为碎片 m/z 和强度。支持空格、逗号或 Tab 分隔。":paired?"每行一对 Q1 与 Q3，须来自同一分析对象。":"仅输入 m/z 数值，用空格分隔，不含强度。";
    html+=`<div id="load"><label for="text">${title}</label><input type="file" id="file" accept=".txt,.tsv,.csv"><button class="link" type="button" id="import">导入文件</button></div>
       <textarea id="text" name="text" spellcheck="false" rows="${msms()?6:4}" required>${esc(spec.text)}</textarea><p class="hint">${hint}</p>`;
  }
  $("#fields").innerHTML=html;
  $("#run").innerHTML=(lib()?"检索方法":"开始筛查")+icon("run");
  if(archive){
    for(const sel of ["#example","#import","#run"])if($(sel))$(sel).hidden=true;
    $("#input h2").textContent="案例输入";
    $("#input .hint")?.remove();
    $("#fields").insertAdjacentHTML("beforeend",'<p class="note">已保存的本地计算结果。切换采集模式可查看其他案例。分析新样本请运行“启动谱探”。</p>');
  }
  $("#route")?.addEventListener("change",e=>example(e.target.value));
  $("#import")?.addEventListener("click",()=>$("#file").click());
  $("#file")?.addEventListener("change", async e=>{
    const f=e.target.files[0], old=$("#text");
    if(!f)return;
    try{
      if(f.size>120000)throw Error("文件过大，请导入不超过 120 KB 的单个对象。");
      const text=new TextDecoder("utf-8",{fatal:true}).decode(await f.arrayBuffer());
      if($("#text")===old){old.value=text;dirty();}
    }catch(ex){error(f.size>120000?ex.message:"读取失败，请使用 UTF-8 文本。");}
    e.target.value="";
  });
}
function dirty(){
  version++; result=null; error(""); $("#output").hidden=true;
  msg("输入已更新，请重新运行分析。");
}
function setBusy(flag) {
  busy=flag;
  document.querySelectorAll("#input input,#input select,#input textarea,#input button,nav button,#output button").forEach(x=>{
    x.disabled=flag||Boolean(archive && x.closest("#input") && x.id!=="route");
  });
}
async function run(action="local"){
  if(busy)return;
  if(action==="online" && !confirm(`将向 ${cfg.provider} 的 ${cfg.model} 发送峰表、仪器、碰撞能及工具证据，可能产生 API 费用。请确认这些数据允许外发。继续本次分析？`))return;
  const data=action==="local"?{...Object.fromEntries(new FormData($("#input"))),route}:lastInput;
  const current=++version;
  if(action==="local"){$("#output").hidden=true;result=null;}
  error(""); setBusy(true);
  msg(action==="online"?"正在在线解读，请等待模型完成工具调用…":action==="supplement"?"本机正在推断分子式并检索类似谱，首次加载可能需要一些时间…":"正在本机检索与核对候选…");
  try{
    let body;
    if(archive){
      if(action!=="local")throw Error("离线案例不执行新请求。");
      body=archive.results[route];
    }else{
      const resp=await fetch("/api/analyze",{method:"POST",headers:{"Content-Type":"application/json","X-Session":token},
        body:JSON.stringify({...data,action,confirm:action==="online"})});
      body=await resp.json();
      if(!resp.ok)throw Error(body.error || "计算失败，请检查输入。");
    }
    if(current!==version)return;
    if(action==="local"){ lastInput=archive?cfg.examples[route]:data;result=body;selected=0;tab="candidates";showAll=false; }
    else if(action==="supplement"){result.supplement=body;tab="proof";}
    else {result.agent=body.agent;tab="agent";}
    msg("");render();$("#output").hidden=false;
    if(action!=="local")$(".tabs")?.scrollIntoView({block:"start"});
  }catch(ex){
    msg("");error(ex instanceof TypeError?"连接本地工具失败，请确认启动窗口仍在运行。":
      ex.message.replace("请用 --transition","请切换到离子通道").replace("请选择对应 --route","请选择对应采集模式"));
  }finally{setBusy(false);}
}
function example(r){if(busy)return;fields(r);run();}
function spectrum(c){
  const peaks=result.peaks, high=Math.max(...peaks.map(p=>p[1]));
  const upper=Math.max(result.precursor_mz,...peaks.map(p=>p[0]));
  const scale=10**Math.floor(Math.log10(upper/4));
  const tick=[1,2,2.5,5,10].map(v=>v*scale).find(v=>v>=upper/5) || scale*10;
  const xmax=Math.max(upper*1.025,5*tick);
  const dx=m=>39+456*m/xmax, dy=i=>152-119*i/high;
  const ids=c?.matched_peak_ids || [];
  const text=(x,y,s,anchor="middle",cls="")=>`<text x="${x}" y="${y}" text-anchor="${anchor}" class="${cls}">${esc(s)}</text>`;
  let s='<svg class="chart" viewBox="0 0 518 185" role="img" aria-label="输入的碎片峰图，横轴为质荷比，纵轴为相对强度百分数">';
  for(const level of [0,50,100]){
    const y=dy(high*level/100);
    s+=`<line x1="39" y1="${y}" x2="495" y2="${y}" stroke="${level?"#dee8e9":"#95adb4"}"/>`+text(32,y+4,level,"end");
  }
  for(let i=0;i<=4;i++)s+=text(dx(tick*i),172,+(tick*i).toPrecision(5));
  s+=text(32,14,"%","end");
  s+=text(514,172,"m/z","end");
  const labels=[];
  for (const [id,[m,i]] of peaks.entries()){
    const x=dx(m),y=dy(i),hit=ids.includes("p"+(id+1));
    s+=`<line x1="${x}" y1="152" x2="${x}" y2="${y}" stroke="${hit?"#00796d":"#8da1ae"}" stroke-width="${peaks.length>50?1.6:3.4}"><title>p${id+1} · m/z ${m} · ${(100*i/high).toFixed(1)}%</title></line>`;
  }
  for (const [m,i] of [...peaks].sort((a,b)=>b[1]-a[1]).slice(0,12)){
    const x=Math.min(473,Math.max(57,dx(m))),y=dy(i)-7;
    if(labels.length<6&&!labels.some(([a,b])=>Math.abs(a-x)<80&&Math.abs(b-y)<19)){
      labels.push([x,y]);s+=text(x,y,m.toFixed(4),"middle","mz");
    }
  }
  const cp=result.fragment_comparison;
  return `<div class="plot"><div class="row"><h3>MS/MS 碎片谱</h3><div class="legend"><span><i></i>当前候选匹配</span><span><i class="other"></i>其他输入峰</span></div></div>
    ${s}</svg><div class="caption"><span>匹配碎片 <strong>${c?.matched_peak_count??"—"} / ${cp?.input_fragment_count??"—"}</strong></span>
    <span>解释强度占比 <strong>${pct(c?.explained_intensity_fraction)}</strong></span></div></div>`;
}
function label(c) {
  return c?.abbreviation || c?.methods?.records?.find(r=>r.abbreviation)?.abbreviation || (c?.identifier?"CID "+c.identifier:"");
}
function structure(c){
  return c?.structure_png?`<img alt="数据库候选结构示意图" src="${esc(c.structure_png)}">`:"";
}
function top(c){
  const n=result.candidate_count??result.candidates.length;
  const extra=result.truncated?"（仅列前 "+result.candidates.length+" 项）":"";
  const titles= msms() ? [label(c)||"未找到候选",result.status==="tentative_candidates"?"暂定候选":result.status==="no_fragment_support"?"缺少碎片支持":"无候选"]
   : isHR()?["准确质量查询",n+" 个候选"+extra] : lib()?["文献方法查询",n+" 组记录"+extra] : [routes[route].split(" · ")[0]+" 通道查询",n+" 个候选"+extra];
  const sub=msms()?`${esc(c?.identifier?"CID "+c.identifier+"　·　":"")}m/z ${result.precursor_mz}　·　${esc(result.adduct)}　·　${esc(result.instrument)}　·　${esc(result.energy)}`:
    isHR()?`m/z ${result.mz}　·　${esc(result.adduct)}　·　±${result.ppm} ppm`:lib()?esc(result.query)+"　·　"+esc(result.platform==="all"?"LC 与 GC":result.platform):
    esc([result.ion_source, result.polarity, result.transitions?.map(x=>x.join(" → ")).join("，")||result.ions?.join(" / "),"±"+result.tolerance_da+" Da"].filter(Boolean).join("　·　"));
  const more=msms()?`<button class="outline" data-act="supplement">${result.supplement?"查看补充证据":"分子式与类似谱"}</button>
    ${cfg.online?'<button class="outline" data-act="online">在线解读 · 需确认</button>':""}`:"";
  const controls=`<div class="actions">${more}<button data-act="download" class="outline">${icon("export")}导出 JSON</button><button data-act="print" class="outline">${icon("print")}打印</button></div>`;
  let display="";
  if(msms()){
    const molecules= c ? `<div class="molecule"><div class="row"><span class="chem">${fmt(c.formula)}</span><small>质量偏差 ${esc(c.mass_error_ppm)} ppm</small></div>
          ${structure(c)}<p class="caption">${esc(c.name)}</p></div>` : "";
    display=`<div class="spectra">${spectrum(c)}${molecules}</div>`;
  } else if(c)display=`<div class="standalone">${structure(c)}<div><h3>${esc(c.name)}</h3>
         <p class="detail">${fmt(c.formula)}　·　${esc(c.cas?"CAS "+c.cas:c.identifier?"CID "+c.identifier:"")}<br>${esc(c.inchikey)}</p></div></div>`;
  let warn;
  if(!c)warn=result.status==="no_coverage"?"方法库暂无符合该平台与条件的有效记录。请检查离子源与极性。":"当前条件下没有候选。请核对输入与采集模式，不能据此判断样品中不存在目标物。";
  else if(msms()){
    const tied=result.candidates.filter(v=>v.identifier!==c.identifier && v.formula===c.formula && c.matched_peak_ids?.length && String(v.matched_peak_ids)===String(c.matched_peak_ids));
    warn=tied.length?`与 CID ${tied.map(x=>x.identifier).join("、")} 的分子式和匹配峰集合相同，现有碎片无法区分这些候选。`:
      !c.matched_peak_count?"该候选缺少可核对的碎片支持，仅保留为质量线索。":"碎片匹配由 MetFrag 预测。候选排序综合碎裂分和数据库注释，不能当作检出概率。";
    if(result.reranked_zero_support)warn+=" C3 首位未解释碎片，已优先展示有碎片支持的候选。";
    if(result.candidate_pool_truncated)warn+=" 候选池达到检索上限。";
    if(result.prefiltered_identifiers.length)warn+=" 存在未经评分的预过滤候选。";
  } else if(isMethod())warn=(n>1?"这些候选共用所查通道，不能唯一判定结构。":"仅找到一组相符的方法记录，仍需核实样品。")+" 通道匹配不代表检出。";
  else warn=lib()?result.method_note:result.note;
  return `<section class="sheet pad"><div class="row heading"><div class="name"><div class="titleline"><h1>${esc(titles[0])}</h1><span class="pill">${esc(titles[1])}</span></div><p class="subtitle">${sub}</p></div>${controls}</div>
      ${display}<p class="warn">${esc(warn)}</p>${result.method_warning?'<p class="warn">'+esc(result.method_warning)+'</p>':""}
     </section>`;
}
function table(headers,rows){
  return `<div class="scroller"><table><thead><tr>${headers.map(h=>"<th>"+h+"</th>").join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
}
function candidates(){
  let cols=["序号","候选名称"];
  if(msms())cols.push("分子式","Δ ppm","解释强度","C3 得分","文献记录");
  else if(isHR())cols.push("分子式","Δ ppm","文献记录");
  else if(lib())cols.push("分子式","CAS","文献记录","来源组");
  else cols.push("分子式","CAS","相符方法组");
  const rows=result.candidates.map((c,i)=>{
    const methods=c.methods;
    const name=label(c);
    const title=(name&&!name.startsWith("CID ")?name:c.name)||c.inchikey;
    let cells=`<td>${String(i+1).padStart(2,"0")}</td><td><button data-index="${i}" title="${esc(c.name)}" aria-pressed="${i===selected}">${esc(title)}</button><small>${esc(c.identifier?"CID "+c.identifier:c.inchikey.slice(0,14))}</small></td><td>${fmt(c.formula)}</td>`;
    if(isHR()){
      cells+=`<td class="num">${esc(c.mass_error_ppm??"—")}</td>`;
      if(msms())cells+=`<td>${pct(c.explained_intensity_fraction)}${c.explained_intensity_fraction!=null?'<meter aria-label="解释强度占比" min="0" max="1" value="'+c.explained_intensity_fraction+'"></meter>':""}</td><td class="num">${c.c3_score.toFixed(3)}</td>`;
      cells+=`<td>${methods?.record_count??"—"}</td>`;
    }else{
      cells+=`<td>${esc(c.cas||"—")}</td>`+(lib()?`<td>${methods.record_count}</td><td>${methods.source_count}</td>`:`<td>${c.evidence.length}</td>`);
    }
    return `<tr data-index="${i}" class="selectable ${i===selected?"current":""}">${cells}</tr>`;
  });
  const foot=msms()?`已评分 ${result.unique_scored_connectivities} 种连接结构，展示前 ${rows.length} 个。C3 综合碎裂、文献、专利和注释类型。`:isHR()?"同质量候选的次序不表示可信度。":"按记录列出，次序不表示可信度。";
  return table(cols,rows)+`<p class="tablefoot">选择候选可切换详情。${foot}</p>`;
}
function methods(c){
  const m=c.methods;
  if(isMethod()){
    return `<div class="pad"><h3>同一方法下的通道记录</h3><p class="detail">${esc(c.name)} · ${c.evidence.length} 组</p>`+c.evidence.map((e,i)=>
     `<details ${i===0?"open":""}><summary>${esc(e.ion_source)} · ${esc(e.acquisition)} · ${esc(e.source_key)}</summary>
     <p>${esc([e.reported_adduct,e.column,e.instrument,e.retention_time].filter(Boolean).join("　·　"))}</p>
     ${e.matches.map(v=>`<p>输入 ${esc(v.observed.join(" → "))}</p>`+v.settings.map(s=>`<p class="detail">${esc(s.record_id)}　原记录 ${esc(s.selected||"—")} / ${esc(s.characteristic||"—")}　CE ${esc(s.collision_energy||"—")}</p>`).join("")).join("")}
     <p class="detail">${esc(e.citation||e.source_key)}</p></details>`).join("")+`<p class="hint">各行保留原始离子值和单位。斜杠分列原记录字段，单级离子不组成离子对。</p></div>`;
  }
  if(!m?.record_count)return '<div class="pad"><div class="empty">未找到与完整 InChIKey 关联的合格方法记录。候选排序不受影响。</div></div>';
  const rows=m.records.slice(0,showAll?undefined:6).map((r,i)=>{
    const paired=r.level==="MS/MS"&&r.mode.includes("MRM")&&r.granularity==="SINGLE_VALUE_OR_BLANK"&&r.selected&&r.characteristic;
    return `<tr><td>${esc(r.platform)} · ${esc(r.source||"未注明")}<small>${esc(r.mode||r.level)}　${esc(r.adduct)}</small></td>
      <td>${esc(r.selected||"—")} ${paired?"→":"/"} ${esc(r.characteristic||"—")}</td><td>${esc(r.ce||"—")}</td><td>${esc(r.rt||"—")}</td>
      <td><button data-record="${i}">${esc(r.record_id)}</button><small>${esc(lib()?r.source_key:r.context)}</small></td></tr>`;
  });
  return `<div class="details-head"><h3>${esc(label(c)||c.name)} · ${m.record_count} 条文献记录 · ${m.source_count} 个来源组</h3>
      <p class="detail">${esc(c.inchikey)}　点记录号查看出处。斜杠仅分隔原始字段。</p></div>`+
      table(["采集方式","记录离子 m/z","碰撞能","保留时间","记录与条件"],rows)+
      `<p class="tablefoot">${m.records.length>6?'<button data-act="expand" class="link">'+(showAll?"收起记录":"展开 "+m.records.length+" 条记录")+'</button>　':""}${m.truncated?"仅载入前 "+m.records.length+" 条。":""}${esc(result.method_note)}</p>
      <div id="record" class="pad"></div>`;
}
function showRecord(index, scroll){
  const el=$("#record");
  if(!el)return;
  const r=result.candidates[selected].methods.records[index];
  el.innerHTML=`<h3>${esc(r.record_id)} · ${esc(r.name)}</h3>
   <p class="detail">CAS ${esc(r.cas||"未记录")}　·　${esc(r.quality)}<br>色谱柱　${esc(r.column||"未记录")}<br>仪器　${esc(r.instrument||"未记录")}<br>样本类型　${esc(r.matrix||"未记录")}</p>
   <p class="detail">${esc(r.citation||r.source_key)}<br>来源组　${esc(r.source_group)}</p>`;
  if(scroll)el.scrollIntoView({block:"nearest"});
}
function proof(c){
  const x=c?.exposure,cp=result.fragment_comparison;
  let html='<div class="pad">';
  if(c)html+=`<h3>${esc(c.name)}</h3><p class="detail">${esc(c.inchikey||"")}　${esc(c.identifier?"CID "+c.identifier:"")}</p>`;
  if(x)html+=`<p class="detail">PubChemLite　PubMed ${x.pubmed_count}　专利 ${x.patent_count}　注释类型 ${x.anno_type_count}<br>${esc(x.environmental_tags.join(" · ")||"无附加标签")}</p>`;
  if(msms()){
    const sup=result.supplement;
    html+=`<h3>本地分析记录</h3><p class="detail">实测母离子 ${result.precursor_mz}　${esc(result.adduct)}　·　中性质量窗口 ±${result.ppm} ppm<br>
      PubChemLite 检索与 MetFrag 评分得到 ${result.unique_scored_connectivities} 种连接结构。${c?"当前候选在 C3 中排第 "+c.c3_rank+"，碎裂分 "+c.fragmenter_score.toFixed(3)+"。":""}</p>`;
    if(cp?.input_fragment_count){
      html+=table(["峰编号","m/z","相对强度 / %","当前候选"],Object.entries(cp.peaks).map(([id,[m,i]])=>`<tr><td>${esc(id)}</td><td>${m}</td><td>${(i/10).toFixed(2)}</td><td>${!c?.matched_peak_ids?"未核对":c.matched_peak_ids.includes(id)?"匹配":"未匹配"}</td></tr>`));
      html+='<p class="hint">仅列母离子排除窗口以下的碎片。强度以输入基峰为 100%。</p>';
    }
    if(result.cues.pfas_diagnostic_fragments.length)html+=`<p class="detail">非特异性含氟或相关碎片线索　${esc(result.cues.pfas_diagnostic_fragments.map(f=>f.ion+" ("+f.mz+")").join("，"))}</p>`;
    if(sup){
      html+='<h3>msbuddy 分子式</h3><p class="detail">无 MS1 同位素包络。分子式按引擎顺序列出，未确认为唯一解。</p>';
      const ff=sup.formula?.msbuddy_top_formulas||[];
      if(ff.length)html+=table(["名次","分子式","Δ ppm","解释峰数"],ff.map(v=>`<tr><td>${v.rank}</td><td>${fmt(v.formula)}</td><td>${v.mass_error_ppm}</td><td>${v.ms2_explained_peaks??"—"}</td></tr>`));
      else html+=`<p class="detail">${esc(sup.formula_warning||"无可用分子式。")}</p>`;
      html+='<h3>MassBank 相似谱</h3><p class="detail">比较同加合物参考谱，修正余弦相似度不表示结构相同。</p>';
      const aa=sup.analogs?.analogs||[];
      if(aa.length)html+=table(["参考物","Δ m/z","修正余弦","匹配峰"],aa.map(v=>`<tr><td>${esc(v.ref_name)}<small>${esc(v.ref_db_id)}</small></td><td>${v.delta_mz_da}</td><td>${v.modified_cosine}</td><td>${v.modified_matched_peaks}</td></tr>`));
      else html+=`<p class="detail">${esc(sup.analog_warning||"没有达到相似度阈值的参考谱。")}</p>`;
    }
  }
  return html+"</div>";
}
function agent(d){
  const old=d.kind==="historical";
  return `<div class="pad"><h3>${old?"公开谱图 · 历史运行回放":"本次在线模型解读"} · ${esc(d.level)}</h3>
   <p class="detail">${esc(d.model)}　${d.calls} 轮　${d.tokens.toLocaleString()} tokens　${d.seconds} 秒</p>
   <p class="note">${old?"读取已保存的 "+esc(d.file)+"。该次运行早于 LC/GC 方法库接入，未重新请求模型。":"已完成本次联网请求。"}${esc(d.audit.review_reason||"")}</p>
   <p class="detail">${esc(d.tools.map(t=>toolNames[t]||t).join(" → "))}</p>
   ${d.candidates.map(c=>`<details><summary>${c.rank}. CID ${esc(c.identifier)}　${fmt(c.formula)}</summary><p>${esc(c.name)}</p><p class="detail">${esc(c.rationale)}</p></details>`).join("")}
   ${!d.candidates.length?"<p>模型未给出结构候选。"+fmt(d.formula)+"</p>":""}
   <details><summary>模型提交的证据摘要</summary>${d.evidence.map(line=>`<p class="detail">${esc(line)}</p>`).join("")}</details></div>`;
}
let showAll=false;
function render(){
  const c=result.candidates[selected],n=result.candidates.length;
  const options=[];
  if(c){
    options.push(["candidates",isHR()?"候选对比":"查询结果",n]);
    options.push(["methods",isMethod()?"通道出处":"文献方法",isMethod()?c.evidence.length:c.methods?.record_count]);
  }
  if(c||msms())options.push(["proof","证据详情"]);
  if(result.replay)options.push(["replay","模型回放"]);
  if(result.agent)options.push(["agent","在线解读"]);
  if(!options.some(([t])=>tab===t))tab=options[0]?.[0];
  const tabs=options.map(([t,title,count])=>`<button data-tab="${t}" aria-pressed="${t===tab}">${title}${count!=null?"<span>"+count+"</span>":""}</button>`).join("");
  const panel=tab==="candidates"?candidates():tab==="methods"?methods(c):tab==="proof"?proof(c):tab?agent(result[tab]):"";
  const from=result.example_accession?"公开示例 "+esc(result.example_accession):isHR()?"当前输入":"方法库查询";
  $("#output").innerHTML=top(c)+(options.length?`<section class="sheet"><div class="tabs">${tabs}</div>${panel}</section>`:"")+
       `<p class="hint">${from}　·　${archive?"案例回放，生成时":"本地"}查询耗时 ${result.elapsed_sec} 秒（含可用缓存）</p><p class="print-only">${esc(JSON.stringify(lastInput))}</p>`;
  if(tab==="methods")showRecord(0,false);
}
$("#output").addEventListener("click",e=>{
  const t=e.target.closest("button,[data-index]");
  if(!t||busy)return;
  const a=t.dataset.act;
  if(a==="download"){
    const blob=new Blob([JSON.stringify({input:lastInput,result},(key,v)=>key==="structure_png"?undefined:v,2)],{type:"application/json"});
    const link=document.createElement("a");link.href=URL.createObjectURL(blob);link.download="SpecDetective_"+route+"_"+Date.now()+".json";link.click();setTimeout(()=>URL.revokeObjectURL(link.href),2000);
  }else if(a==="print")window.print();
  else if(a==="expand"){showAll=!showAll;render();$(".tabs").scrollIntoView({block:"nearest"});}
  else if(a==="supplement"&&result.supplement){tab="proof";render();$(".tabs").scrollIntoView({block:"start"});}
  else if(a)run(a);
  else if(t.dataset.record!=null)showRecord(Number(t.dataset.record),true);
  else{
    if(t.dataset.index!=null){selected=Number(t.dataset.index);showAll=false;}
    if(t.dataset.tab)tab=t.dataset.tab;
    render();
    const focus=t.dataset.tab?'[data-tab="'+tab+'"]':'button[data-index="'+selected+'"]';
    $(focus)?.focus({preventScroll:true});
  }
});
$("#help").onclick=()=>$("#guide").showModal();
$("#input").onsubmit=e=>{e.preventDefault();run();};
$("#fields").addEventListener("input",e=>{if(!["file","route"].includes(e.target.id))dirty();});
$("#example").onclick=()=>{if(cfg&&route)example(route);};
document.querySelectorAll("nav button").forEach(b=>b.onclick=()=>{if(cfg)example(b.dataset.mode);});
async function init(){
  try{
    if(archive){
      cfg=archive.config;
      $("#guide h2").textContent="离线展演 · 固定案例";
      $("#guide p").textContent="本页仅回放七个固定案例。切换上方功能与左侧采集模式，点击候选行查看对应结构、证据与来源。需要导入新数据时，请双击“启动谱探”。";
    }else{
      const resp=await fetch("/api/config");
      if(!resp.ok)throw Error();
      cfg=await resp.json();
    }
    $("#net").textContent=archive?"离线案例回放":cfg.online?"在线解读可选":cfg.online_warning?"模型未配置 · 仅本机":"仅本机运行";
    $("#libVersion").textContent=cfg.library?.release||"校验异常";
    $("#coverage").textContent=cfg.library?`符合关联条件的 LC 记录 ${cfg.library.eligible_rows.LC.toLocaleString()} 条，GC 记录 ${cfg.library.eligible_rows.GC.toLocaleString()} 条。`:"请检查方法库文件。";
    example("hrms-msms");
  }catch(ex){msg("本地服务连接失败，请重新启动谱探。");}
}
init();
