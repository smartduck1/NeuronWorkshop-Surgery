/* Local controls for Pocket Workshop. All user-supplied text is escaped. */
(()=>{
"use strict";
const K=globalThis.NeuronPocket,$=id=>document.getElementById(id);
const sample=JSON.parse($("sample").textContent), main=$("main"), dialog=$("dialog");
const html=x=>String(x).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const svg={
 open:"M3 18V5h7l3 3h8v3M3 18l3-7h16l-3 8H3z",file:"M14 3H5v18h14V8zM14 3v6h5M9 15h6M9 12h2",
 save:"M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",swap:"M3 7h17l-4-4m4 14H3l4 4",
 edit:"M17 3l4 4-13 13-5 1 1-5zM14 6l4 4",test:"M4 5h16v14H4zM8 12l3 3 6-6",
 history:"M3 11a9 9 0 1 1 3 8M3 5v6h6m3-4v5l3 2",close:"M6 6l12 12M18 6 6 18",
 play:"M7 4v16l13-8z",plus:"M12 5v14M5 12h14",grid:"M3 3h7v7H3zm11 0h7v7h-7zM3 14h7v7H3zm11 0h7v7h-7z",
};
const icon=n=>n?`<svg viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.9" fill="none" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${svg[n]}"/></svg>`:"";
const btn=(id,label,ic="",style="",arg="",dis=false)=>`<button type="button" class="${style}" data-do="${id}" data-val="${html(arg)}" ${dis?"disabled":""}>${icon(ic)}${html(label)}</button>`;
const chip=(text,style="")=>`<span class="chip ${style}">${html(text)}</span>`;
const card=(name,body,aside="",pad=true)=>`<section class="card"><div class="head"><h2>${html(name)}</h2>${aside}</div>${pad?`<div class="pad stack">${body}</div>`:body}</section>`;
const input=(id,name,ext=".json")=>`<label>${html(name)}<input type="file" id="${id}" ${ext?'accept="'+ext+'"':""}></label>`;
const brief=x=>x.slice(0,10)+"…"+x.slice(-6);
const number=(n,p=8)=>Number.isFinite(n)?String(Number(n.toPrecision(p))):"Nonfinite";
const size=n=>n>=1024**3?(n/(1024**3)).toFixed(2)+" GiB":n>=1048576?(n/1048576).toFixed(1)+" MiB":n>=1024?(n/1024).toFixed(1)+" KiB":n+" bytes";
const width=s=>s.shape.length?s.shape.join(" × "):"Scalar";
const dim=t=>`<span class="muted">${html(t)}</span>`;
const opt=(id,value,label,current)=>`<option value="${html(value)}" ${current===value?"selected":""}>${html(label)}</option>`;
const tag=(title,value)=>`<div class="value"><small>${html(title)}</small><code>${html(value)}</code></div>`;
let book=null, tensor=null,tensors=[],coordinate=[],tab="edit",picker=false,report=null,results=null,runner=null,panel=null;
let operation="add",amount="0.01",label="",indexFilter="",baselineFile=null,packageData=null;
let busy=false,dirty=false,noticeTimer,renderId=0,matrixId=0;
const step=()=>book.head?"Checkpoint "+book.head:"Original";
const selected=()=>book.head?book.nodes[book.head-1].label:"Unedited weights";
const named=(suffix)=>book.file.name.replace(/\.[^.]+$/,"")+"-step"+book.head+suffix;
const newName=()=>book.file.name.replace(/(\.[^.]+)?$/,(_,ext)=>"-step"+book.head+(ext||""));
function tell(message,error=false){
  if(error&&dialog.open&&$("issue")){$("issue").textContent=message;return;}
  const box=$("message");box.hidden=false;box.textContent=message;box.className=error?"error":"";
  clearTimeout(noticeTimer);noticeTimer=setTimeout(()=>box.hidden=true,error?9000:3600);
}
dialog.addEventListener("cancel",e=>{if(busy)e.preventDefault();});
function dismiss(){if(dialog.open)dialog.close();dialog.innerHTML="";}
function modal(title,body,actions=""){
  dismiss();
  dialog.innerHTML=`<div class="head"><h2 id="dialog-title">${html(title)}</h2><button data-do="close" class="ghost" aria-label="Close dialog">${icon("close")}</button></div><div class="pad stack">${body}<div id="issue" role="alert"></div>${actions?`<div class="actions">${actions}</div>`:""}</div>`;
  dialog.showModal();
}
function check(ok,why){if(!ok)throw Error(why);}
async function task(title,fn,keep=false){
  if(busy)return;
  busy=true;$("message").hidden=true;
  const b=$("busy");b.hidden=false;
  main.inert=$("toolbar").inert=true;
  if(dialog.open&&!keep)dismiss();
  const progress=async (label,now,total)=>{
    b.querySelector("strong").textContent=label;
    const p=b.querySelector("progress");
    if(total){p.max=total;p.value=now;}else p.removeAttribute("value");
    if(total>4*1024*1024||total<100000)await new Promise(resolve=>setTimeout(resolve,0));
  };
  try{await progress(title,0,0);await fn(progress);}
  catch(e){tell(e.message||String(e),true);}
  finally{main.inert=$("toolbar").inert=false;b.hidden=true;busy=false;}
}
function download(file,name){
  const link=document.createElement("a"),url=URL.createObjectURL(file);
  link.href=url;link.download=name.replace(/[\\/:*?"<>|\u0000-\u001f]/g,"_");
  document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),90000);
}
const jsonSave=(obj,name)=>download(new Blob([JSON.stringify(obj,null,2)+"\n"],{type:"application/json"}),name);
const pickFile=(id,why)=>{const f=$(id)?.files?.[0];check(f,why||"Select a file first");return f;};
async function jsonFile(file){
  check(file.size<=64*1024*1024,"Use a JSON file under 64 MiB");return K.parse(new TextDecoder("utf-8",{fatal:true}).decode(await file.arrayBuffer()));
}
function picture(){
  const lines=[],circles=[];
  const columns=[3,5,4,2].map((n,i)=>Array.from({length:n},(_,j)=>[28+i*102,j*41+106-20.5*(n-1)]));
  columns.forEach((c,i)=>c.forEach(([x,y],j)=>{
    if(i>0)for(const [a,b] of columns[i-1]){
      const highlight=(i===2&&j===2&&b===65)||(i===1&&j===1&&b===106)||(i===3&&j===0&&b===126.5);
      lines.push(`<path d="M${a} ${b} L${x} ${y}" stroke="${highlight?"#b8ffdd":"#467a76"}" stroke-width="${highlight?"3":"1.1"}"/>`);
    }
    const pick=i===2&&j===2;
    circles.push(`${pick?`<circle cx="${x}" cy="${y}" r="16" fill="none" stroke="#a1eacc"/>`:""}<circle cx="${x}" cy="${y}" r="8" fill="${pick?"#ffce8a":i===1&&j===1||i===3&&j===0||i===0&&j===1?"#abf2d9":"#1f4e4e"}" stroke="#99d5c8" stroke-width="1.7"/>`);
  }));
  return `<div class="illustration" aria-label="Illustration of a changed connection in a neural network"><div class="pair"><span>One connection</span><span class="chip">Illustration</span></div><svg viewBox="0 0 362 212" role="img">${lines.join("")}${circles.join("")}</svg><div class="pair"><code>Original</code><span>→</span><code>Checkpoint</code><span>→</span><code>Export</code></div></div>`;
}
function start(){
  $("toolbar").innerHTML=`<span class="offline">Runs in this tab</span>${btn("about","Guide","file")}`;
  main.innerHTML=`<div class="stack"><section class="lead"><div><div class="eyebrow">Local weight editor</div>
    <h1>Edit a model in your browser.</h1>
    <p>Inspect a weight, save a branch and bake a new copy when you’re ready. Your files stay on this device.</p>
    <div class="actions">${btn("open","Open model","open","primary") }${btn("example","Try the example","play")}</div>
    <div class="hint">SafeTensors, NPY and mapped binary files</div></div>${picture()}</section>
    <section class="cards">${[
     ["history","Resume a branch","Open your original file and a saved notebook. Trace a result back to its first changed coordinate.","resume","Resume edits"],
     ["swap","Apply or undo a patch","Use a verified .nwd file from Workshop to change or restore a single file in any format.","transfer","Use a patch"],
     ["grid","Check actual answers","Test a small dense classifier and see which answers improved, regressed or stayed correct.","example-test","Compare an example"]
    ].map(([ic,title,text,action,name])=>`<section class="card"><div>${icon(ic)}<h2>${title}</h2><p>${text}</p></div>${btn(action,name)}</section>`).join("")}</section>
    <div class="pair links"><span>Keep the original model and save your notebook before closing this tab.</span><span>One HTML file · No server required</span></div></div>`;
}
function askOpen(resume){
  modal(resume?"Resume a notebook":"Open a model",`${dirty?'<div class="notice caution">Opening another model will close your current notebook. Download it first to keep your work.</div>':""}
  ${input("file","Original model file","")}${input("companion",resume?"Saved notebook (.pocket.json)":"Optional single-file binary map (.wsp.json)")}
  <p class="muted">${resume?"Select the exact original file, even if you already exported a different branch.":"Use a single SafeTensors file, little-endian C-order NumPy array, or raw binary file with a matching v1 map. Only floating-point tensors are editable."}</p>`,
  btn("load",resume?"Resume":"Open model","open","primary",resume?"resume":"open"));
}
async function loadExample(test){
 const file=new File([Uint8Array.from(atob(sample.data),c=>c.charCodeAt(0))],sample.name);
 const next=await K.Notebook.open(file);
 const specs=sample.target.map((value,i)=>({target:"classifier",index:[Math.floor(i/5),i%5],op:"set",value}));
 await next.stage("Reverse the decision",specs.map(o=>({...o,op:"scale",value:-1})));
 next.checkout(0);await next.stage("Fit on more examples",specs);
 await setBook(next,test);
}
async function setBook(next,test){
  book=next;tensors=[...book.tensors.values()];tensor=tensors.find(t=>t.editable)||tensors[0];
  coordinate=tensor.shape.map(()=>0);report=results=null;
  picker=false;indexFilter="";label="";operation="add";amount="0.01";
  const source=Uint8Array.from(atob(sample.data),c=>c.charCodeAt(0));
  const demo=book.sha256===K.hex(K.hashBytes(source));
  runner=demo?sample.runner:null;panel=demo?sample.panel:null;dirty=false;
  tab=test?"test":"edit";
  if(demo)report=await K.trial(book,runner,panel);
  await render(true);
}
function choose(k){
  tensor=tensors[k];coordinate=tensor.shape.map(()=>0);picker=false;tab="edit";render();
}
function showTensors(){
  const search=indexFilter.trim().toLowerCase();
  const rows=[];
  for(let i=0;i<tensors.length&&rows.length<150;i++){
    const t=tensors[i];
    if(search&&!t.name.toLowerCase().includes(search))continue;
    rows.push(`<button class="item ${t===tensor?"active":""}" data-do="tensor" data-val="${i}"><span>${html(t.name)}<small>${html(width(t))} · ${html(t.dtype)}${t.editable?"":" · Read only"}</small></span>${t===tensor?"●":""}</button>`);
  }
  $("tensors").innerHTML=rows.join("")+(rows.length===150?'<div class="hint">Showing the first 150. Refine the filter.</div>':rows.length?"":'<div class="empty">No matching name</div>');
}
function sidebar(){
  function row(id,title,sub){return `<button class="item ${id===book.head?"active":""}" data-do="switch" data-val="${id}"><strong>${id}</strong><span>${html(title)}<small>${html(sub)}</small></span></button>`;}
  return `<div class="stack" id="sidebar">${card("Tensors",`<div class="search"><input type="search" id="filter" aria-label="Filter tensors" value="${html(indexFilter)}" placeholder="Filter by name"></div><div class="list" id="tensors"></div>`,chip(tensors.length),false)}
     ${card("Checkpoints",`<div class="list trace">${row(0,"Original","Base file") }${book.nodes.map(r=>row(r.id,r.label,(r.parent?"From "+r.parent:"From original")+" · "+r.edits.length+" edits")).join("")}</div>
        <div class="pad hairline"><p class="muted">Select any checkpoint. Staging from there creates a new branch.</p></div>`,chip(book.nodes.length),false)}
     <div class="stack tight">${btn("save","Save notebook","save","wide") }${btn("transfer","Use a patch","swap","ghost wide")}</div></div>`;
}
function strip(){
  if(!report||report.revision!==book.head)return "";
  return `<div class="row">${chip(report.baseline+" → "+report.candidate+" of "+report.count)}${chip(report.gains+" gained","positive") }${chip(report.losses+" lost",report.losses?"negative":"")}${report.rewrites?chip(report.rewrites+" correct rewrites","tag"):""}</div>`;
}
function matrix(){
 const t=tensor;
 if(!t.editable)return card(t.name,`<p>This tensor is read-only in Pocket. Select an F16, BF16, F32 or F64 tensor to edit.</p>`,chip(t.dtype));
 return card(t.name,`<div class="pair"><span class="muted">${html(width(t))} · ${size(t.count*t.width)}</span>
  <span class="legend">Negative <i></i> Positive</span></div>
  <div id="matrix" class="matrix" role="group" aria-label="Weight values"></div>
  <div class="pair"><div class="muted" id="range"></div><span class="muted">● Changed since original</span></div>`,chip(t.dtype,"tag"))+
 card("Stage a weight edit",`<div class="inline"><label>Coordinate<input id="coords" class="mono" value="${coordinate.join(", ")}" placeholder="Scalar" ${coordinate.length?"":"readonly"}></label>
    <label>Checkpoint name<input id="label" placeholder="Edit ${book.nodes.length+1}" maxlength="86" value="${html(label)}"></label></div>
    <div class="inline"><label>Operation<select id="operation">${[["add","Add"],["set","Set to"],["scale","Multiply by"]].map(([k,n])=>opt("",k,n,operation)).join("")}</select></label>
    <label>Amount<input id="amount" type="text" inputmode="decimal" value="${html(amount)}"></label></div>
    <div id="preview" aria-live="polite"></div>
    <div class="pair"><span class="hint">Each checkpoint keeps the exact stored bytes.</span>
    <div class="actions">${btn("group","Stage a group")}${btn("stage","Stage edit","plus","primary","",true)}</div></div>`,chip("From "+step().toLowerCase()));
}
function displayIndex(){
  const raw=$("coords").value.trim();
  const index=raw?raw.split(",").map(x=>{check(/^\s*[0-9]+\s*$/.test(x),"Use whole numbers separated by commas");return Number(x);}):[];
  check(index.length===tensor.shape.length&&index.every((v,i)=>v<tensor.shape[i]),"Coordinate must fit shape "+width(tensor));
  return index;
}
function editData(){
  const amount=$("amount").value.trim();
  check(/^[-+]?(?:\d+\.?\d*|\.\d+)(?:[Ee][-+]?\d+)?$/.test(amount)&&Number.isFinite(Number(amount)),"Use a finite amount");
  return {target:tensor.name,index:displayIndex(),op:$("operation").value,value:Number(amount)};
}
let reqId=0;
async function changed(){
  const version=++reqId,sink=$("preview");
  if(!sink)return;
  const button=document.querySelector('[data-do="stage"]');button.disabled=true;
  try{
    const o=editData(),sample=await book.preview(o.target,o.index,o.op,o.value);
    if(reqId!==version||!sink.isConnected)return;
    sink.innerHTML=`<div class="diff">${tag("Original",number(sample.base))}${tag("Current",number(sample.current))}${tag("After storage",number(sample.stored))}</div>
     <p class="hint">${sample.changed?"Byte "+sample.offset+" · "+sample.before+" → "+sample.after+" · Requested "+html(number(sample.requested,11)):"No change survives storage precision. Increase the amount."}</p>`;
    button.disabled=!sample.changed;
  }catch(e){if(reqId===version)sink.innerHTML=`<div class="notice caution">${html(e.message)}</div>`;}
}
async function drawMap(){
  const view=$("matrix");if(!view)return;
  const version=++matrixId;
  const t=tensor,idx=coordinate.slice(),n=t.shape.length,nr=n>1?t.shape[n-2]:1,nc=n?t.shape[n-1]:1;
  const height=Math.min(7,nr),cols=Math.min(innerWidth<580?5:10,nc);
  const first=Math.max(0,Math.min(nr-height,(idx[n-2]||0)-Math.floor(height/2)));
  const left=Math.max(0,Math.min(nc-cols,(idx[n-1]||0)-Math.floor(cols/2)));
  let start=t.start;
  for(let i=0;i<n-2;i++)start+=idx[i]*t.shape.slice(i+1).reduce((a,b)=>a*b,1)*t.width;
  const changes=book.edits,rows=[];
  let limit=0;
  for(let r=first;r<first+height;r++){
    const offset=start+(r*nc+left)*t.width;
    const raw=await K.read(book.file,offset,cols*t.width),line=[];
    for(let c=left;c<left+cols;c++){
      const off=t.width*(c-left),patch=changes.get(offset+off);
      if(patch)raw.set(Uint8Array.from(patch.after.match(/../g),x=>parseInt(x,16)),off);
      const value=K.decode(t.dtype,raw,off);
      if(Number.isFinite(value))limit=Math.max(limit,Math.abs(value));
      const point=idx.slice(0,Math.max(0,n-2));if(n>=2)point.push(r);if(n>=1)point.push(c);
      line.push({value,patch,point});
    }
    rows.push(line);
  }
  if(version!==matrixId||!view.isConnected)return;
  view.style.gridTemplateColumns=`26px repeat(${cols},minmax(54px,1fr))`;
  const single=({value,patch,point})=>{
    const active=point.join(",")===idx.join(",");
    const strength=limit&&Number.isFinite(value)?Math.sqrt(Math.abs(value)/limit):0;
    const rgb=(value<0?[243,176,162]:[95,201,175]).map((v,i)=>Math.round(246+(v-246)*strength));
    return `<button class="cell ${active?"focus":""} ${patch?"marked":""}" style="background:rgb(${rgb.join(",")})" aria-label="Coordinate ${point.join(", ")} value ${html(value)}" title="${html(value)}" data-do="cell" data-val="${point.join(",")}">${html(number(value,3))}</button>`;
  };
  view.innerHTML=`<span></span>${Array.from({length:cols},(_,i)=>`<span>${i+left}</span>`).join("")}${rows.map((line,i)=>`<span>${first+i}</span>${line.map(single).join("")}`).join("")}`;
  $("range").textContent=(n>2?"Slice ["+idx.slice(0,-2).join(", ")+"] · ":"")+"Click a value or enter a coordinate below.";
}
function table(header,rows){
  return `<div class="scroll"><table><thead><tr>${header.map(h=>`<th>${html(h)}</th>`).join("")}</tr></thead><tbody>${rows.map(c=>`<tr>${c.map(v=>`<td>${v}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}
function trace(){
  const nodes=book.lineage();
  return card("Changes along this branch",nodes.length?
  table(["Step","Tensor","Index","Before","Stored"],nodes.flatMap(node=>node.edits.map(e=>{
    const t=book.tensors.get(e.target),get=raw=>number(K.decode(t.dtype,Uint8Array.from(raw.match(/../g),h=>parseInt(h,16))),8);
    return [btn("switch",String(node.id),"","ghost",node.id),html(e.target),html(e.index.join(", ")),get(e.before),get(e.after)];
  }))):'<div class="empty">Choose a checkpoint to see its edits.</div>',chip(book.edits.size+" changed weights"),false);
}
function tests(){
  const order={loss:0,gain:1,rewrite:2,miss:3,retained:4};
  const rows=report?[...report.cases].sort((a,b)=>order[a.status]-order[b.status]):[];
  const color={gain:"positive",loss:"negative",rewrite:"tag"};
  const summary=report?card("Answer comparison",`<div class="pad stack tight">${strip()}
     <p class="muted">One pass per branch in JavaScript. A rewrite that still gives an accepted class stays correct. Check repeats and batches in the full Workshop.</p></div>
      ${table(["Case","Original",step(),"Result"],rows.map(x=>[html(x.id),x.old,x.fresh,chip(x.status,color[x.status])]))}`,
      btn("report","Save comparison","save"),false):"";
  return summary+card("Test a dense classifier",`<p>Choose a runtime and a panel with acceptable class numbers. Each case needs an ID and a numeric input vector. This preview uses the selected stored weights.</p>
   <div class="grid split">${input("runner","Runtime JSON") }${input("panel","Panel JSON") }</div>
   <div class="pair">${dim(runner&&panel?"Existing panel · "+panel.cases.length+" cases. Choose both files to replace it.":"Load one set of cases and a runtime.")}${btn("run","Compare answers","play","primary")}</div>
   <details><summary>Formats and limits</summary><p class="hint">Use the desktop dense runner with a classification output. Supported layers include linear, ReLU, SiLU and tanh. Choose a panel with up to 10,000 cases. Total limits of four million parameters and 80 million multiply-adds per branch apply. The preview cannot grade text, serve other architectures or replace held-out runtime evidence.</p>
   <div class="actions">${btn("runtime-sample","Example runtime") }${btn("panel-sample","Example panel")}</div></details>`)+trace();
}
function bake(){
 const r=results;
 return (r?card("Verified byte recovery",`<div class="notice positive">Reversing the patch reproduced the original SHA-256. This checks the file bytes. Evaluate the model on independent inputs before using it.</div>
   <div class="actions">${btn("download","Download model","save","primary") }${btn("delta","Save .nwd patch","save") }${btn("receipt","Save receipt","file")}</div>
   <div class="stack tight"><h3>Patch SHA-256</h3><code>${r.pin}</code><h3>Baked model SHA-256</h3><code>${r.sha256}</code></div>`,chip(size(r.file.size))):
   card("Bake a new model",`<p>Write the changes at ${html(step().toLowerCase())} into a fresh file. The original stays untouched. The rollback patch and receipt are separate downloads.</p>
   <div class="diff">${tag("Changed weights",book.edits.size)}${tag("Storage",book.format)}${tag("Output size",size(book.file.size))}</div>
   ${strip()}
   ${report?.losses?`<div class="notice negative">This branch lost ${report.losses} previously correct answers in the preview. Save the notebook and repair them before deployment.</div>`:""}
   <label class="check"><input type="checkbox" id="ack">I understand this is a weights-only export. It has no quality approval from a repeated model evaluation.</label>
   <div class="actions">${btn("bake","Bake and check rollback","save","primary","",true) }${btn("save","Save notebook")}</div>`,chip("Weights only","caution")))+
 card("Use the full Workshop",`<p>Save the final stored values as a recipe to stage against the same original model. Use the desktop runtime for repeated tests, batch checks and final approval.</p><div class="actions">${btn("recipe","Save recipe","save","","",!book.edits.size)}${book.map?btn("raw-map","Save map","file"):""}${btn("original","Download original","file")}</div><h3>Original SHA-256</h3><code>${book.sha256}</code>`)+trace();
}
async function render(scroll=false){
  const current=++renderId;
  if(!book){start();return;}
  $("toolbar").innerHTML=`<span class="offline">This device only</span>${btn("about","Guide","file") }${btn("open","Open","open") }${btn("save","Save notebook","save","primary")}`;
  const controls=[["edit","Edit","edit"],["test","Test","test"],["bake","Bake","save"]];
  const info=book.sha256===K.hex(K.hashBytes(Uint8Array.from(atob(sample.data),c=>c.charCodeAt(0))))?
    `<div class="notice ${report?.losses?"caution":"positive"}"><b>Training example</b> · 24 synthetic training rows and a separate fit on 4,096 examples. Compare the two branches on 96 cases. ${report?.losses?"This branch reverses the decision.":""}</div>`:"";
  main.innerHTML=`<div class="pair model"><div><h1>${html(book.file.name)}</h1><p>${book.format} · ${size(book.file.size)} · ${step()} · ${html(selected())}</p></div>
    <div class="actions">${btn("picker","Browse","grid","mobile-picker") }${btn("undo","Parent","history","","",!book.head)}${btn("home","Close file")}</div></div>
    <section class="grid work ${picker?"pick":""}" id="work">${sidebar()}
    <div class="stack"><div class="tabs">${controls.map(([k,n,ic])=>btn("tab",n,ic,tab===k?"active":"",k)).join("")}</div>
    ${info}${tab==="edit"?(report?`<div class="pair">${strip()}${btn("tab","Review answers","","ghost","test")}</div>`:"")+matrix():tab==="test"?tests():bake()}</div></section>
    <div class="pair links"><span>${dirty?"Changes in memory. Download your notebook before leaving.":"Your model stays on this device."}</span><code title="${book.sha256}">SHA-256 ${brief(book.sha256)}</code></div>`;
  showTensors();
  if(scroll){main.focus({preventScroll:true});window.scrollTo(0,0);}
  if(current===renderId&&tab==="edit"&&tensor.editable)await Promise.all([changed(),drawMap()]);
}
function patchDialog(){
  modal("Apply or reverse a patch",`<p>Use a patch for a single file. The input, patch and output hashes must all match. Obtain the patch hash independently if someone sent it to you.</p>
   ${input("before","Starting file","") }${input("patch","Workshop patch",".nwd")}
   <label>Patch SHA-256<input type="text" id="pin" class="mono" autocapitalize="off" autocomplete="off" spellcheck="false"></label>
   <label class="check"><input type="checkbox" id="reverse">Reverse this change from the baked file</label><p class="muted">Use a patch up to 64 MiB with at most 100,000 ranges. For larger changes use the desktop command line.</p>`,
   btn("apply","Verify and prepare","swap","primary"));
}
function about(){
  modal("Working on your own model",`<div class="stack">
   <section><h3>1. Open a file</h3><p>Pocket works offline in this tab. It never sends a model to a server. Choose a single SafeTensors file, a little-endian C-order NPY array or raw bytes with a matching Workshop v1 map. The original remains read-only.</p></section>
   <section><h3>2. Make a reversible change</h3><p>Select a tensor and coordinate. Check the value after storage rounding before staging. A notebook stores up to 8,192 changed coordinates across branches. Use the desktop edition for bulk changes, quantized models and sharded files.</p></section>
   <section><h3>3. Find regressions</h3><p>Use the Test tab to compare a small dense classifier. Verify the results on a separate panel with your target runtime before making claims about quality.</p></section>
   <section><h3>4. Keep your work</h3><p>Download your original and notebook. They are both required to resume. Bake creates a standalone copy and a separate reversible patch. The receipt records file hashes. It is not a signature. The notebook can contain sensitive weights.</p></section>
   <p class="muted">The browser must be able to read the whole file in chunks and download a new file. Browser and device limits apply. Keep space for an additional full copy.</p></div>`,
   btn("close","Done","","primary"));
}
async function updated(){
  report=results=null;
  label="";dirty=true;
  await render();
}
async function handle(action,val){
  if(busy)return;
  switch(action){
  case "open":return askOpen(false);
  case "resume":return askOpen(true);
  case "load":{
    const source=pickFile("file","Select your original model"),extra=$("companion").files[0];
    check(extra||val!=="resume","Select your saved notebook");
    return task("Reading model",async progress=>{
      const data=extra?await jsonFile(extra):null;
      const fresh=val==="resume"?await K.Notebook.resume(source,data,progress):await K.Notebook.open(source,{map:data,progress});
      await setBook(fresh,false);
    });
  }
  case "example":case "example-test":return task("Reading example",()=>loadExample(action==="example-test"));
  case "about":return about();
  case "close":return dismiss();
  case "home":
    if(dirty)return modal("Close this model?","<p>Unsaved edits will leave memory. Keep the original file and your saved notebook together.</p>",btn("discard","Discard changes")+btn("save","Save notebook","save","primary"));
    return handle("discard");
  case "discard":
    dismiss();book=tensor=report=results=runner=panel=packageData=null;tensors=[];dirty=false;
    window.scrollTo(0,0);return render();
  case "save":jsonSave(book.save(),named(".pocket.json"));dirty=false;dismiss();await render();return tell("Keep this notebook and the original model together.");
  case "picker":picker=!picker;$("work").classList.toggle("pick",picker);return;
  case "tab":tab=val;picker=false;return render();
  case "tensor":return choose(Number(val));
  case "switch":case "undo":{
    const id=action==="undo"?book.nodes[book.head-1].parent:Number(val);
    return task("Restoring checkpoint",async progress=>{
      if(id!==book.head)dirty=true;
      book.checkout(id);report=results=null;picker=false;label="";
      try{
        if(runner&&panel&&panel.cases.length<=1000)report=await K.trial(book,runner,panel,progress);
      }finally{await render();}
    });
  }
  case "cell":coordinate=val?val.split(",").map(Number):[];$("coords").value=coordinate.join(", ");
    return Promise.all([drawMap(),changed()]);
  case "stage":{
    const data=editData();
    return task("Staging exact bytes",async()=>{
      await book.stage(label.trim()||"Edit "+(book.nodes.length+1),[data]);coordinate=data.index;
      await updated();tell("Staged checkpoint "+book.head+". The original file is unchanged.");
    });
  }
  case "group":{
    const draft=JSON.stringify([editData()],null,2);
    return modal("Stage multiple coordinates",`<p>Use one object per coordinate. Select set, add or scale. The entire group must succeed. Put repeated coordinates in separate steps.</p>
    <label>Group name<input id="group-label" maxlength="86" value="${html(label||"Group "+(book.nodes.length+1))}"></label>
    <label>Edits in JSON<textarea id="ops" spellcheck="false" rows="10">${html(draft)}</textarea></label>`,btn("commit","Check and stage","plus","primary"));
  }
  case "commit":{
    const ops=K.parse($("ops").value),name=$("group-label").value.trim();check(name,"Enter a label");
    const button=dialog.querySelector('[data-do="commit"]');
    return task("Checking grouped edits",async()=>{
      button.disabled=true;button.textContent="Checking…";
      try{await book.stage(name,ops);}finally{button.disabled=false;button.textContent="Check and stage";}
      dismiss();await updated();
    },true);
  }
  case "run":{
    const a=$("runner").files[0],b=$("panel").files[0];
    check((a&&b)||(!a&&!b&&runner&&panel),"Choose both the runner and panel");
    return task("Comparing answers",async progress=>{
      const r=a?await jsonFile(a):runner,p=b?await jsonFile(b):panel;
      const result=await K.trial(book,r,p,progress);
      runner=r;panel=p;report=result;await render();
    });
  }
  case "runtime-sample":return jsonSave(sample.runner,"runtime.json");
  case "panel-sample":return jsonSave(sample.panel,"cases.json");
  case "report":return jsonSave(report,named(".preview.json"));
  case "recipe":return jsonSave(book.recipe(),named(".recipe.json"));
  case "bake":{
    check($("ack").checked&&book.edits.size,"Confirm a weights-only export from an edited checkpoint");
    return task("Writing stored bytes",async progress=>{results=await book.bake(progress);await render();});
  }
  case "download":return download(results.file,newName());
  case "original":return download(book.file,book.file.name);
  case "raw-map":{
    const map=K.parse(JSON.stringify(book.map));
    for(const t of Object.values(map.tensors))t.file=newName();
    return jsonSave(map,named(".wsp.json"));
  }
  case "delta":return download(results.delta,named(".nwd"));
  case "receipt":return jsonSave({type:"workshop.pocket.receipt.v1",status:"weights-only",source:book.sha256,output:results.sha256,patch:results.pin,
                  checkpoint:book.head,notebook:book.save().digest,rollback_sha256:book.sha256},named(".receipt.json"));
  case "transfer":return patchDialog();
  case "apply":{
    const file=pickFile("before"),patch=pickFile("patch"),pin=$("pin").value.trim(),reverse=$("reverse").checked;
    check(/^[0-9a-fA-F]{64}$/.test(pin),"Enter a complete patch SHA-256");
    return task("Checking patch",async progress=>{
      const outcome=await K.transfer(file,patch,pin,{reverse,progress});
      packageData={blob:outcome.file,name:(reverse?"restored-":"patched-")+file.name};
      modal("Verified file ready",`<p>${reverse?"Restored":"Patched"} ${html(file.name)} · ${size(outcome.file.size)}</p><div class="stack tight"><h3>Result SHA-256</h3><code>${outcome.sha256}</code></div>`,
        btn("patch-download","Download verified copy","save","primary"));
    });
  }
  case "patch-download":return download(packageData.blob,packageData.name);
  }
}
document.addEventListener("click",e=>{
  const node=e.target.closest("[data-do]");
  if(node&&!node.disabled)handle(node.dataset.do,node.dataset.val).catch(err=>tell(err.message||String(err),true));
});
document.addEventListener("input",e=>{
  const id=e.target.id,v=e.target.value;
  if(id==="filter"){indexFilter=v;showTensors();}
  if(id==="label")label=v;
  if(id==="amount"||id==="operation"||id==="coords"){
    if(id==="amount")amount=v;
    if(id==="operation")operation=v;
    if(id==="coords"){
      try{coordinate=displayIndex();drawMap().catch(err=>tell(err.message,true));}catch{/* shown in preview */}
    }
    changed().catch(err=>tell(err.message,true));
  }
  if(id==="ack")document.querySelector('[data-do="bake"]').disabled=!e.target.checked||!book.edits.size;
});
window.addEventListener("beforeunload",e=>{if(dirty){e.preventDefault();e.returnValue="";}});
start();
})();